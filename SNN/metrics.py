"""Classification, spike statistics and grouped/separable hardware cost estimates."""
import math
import numpy as np
import torch
from torch.nn import functional as F

def classification(matrix, classes):
    support=matrix.sum(1); correct=matrix.diagonal()
    precision=correct/np.maximum(matrix.sum(0),1); recall=correct/np.maximum(support,1)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(precision),where=(precision+recall)>0)
    return {'accuracy':float(correct.sum()/matrix.sum()),'balanced_accuracy':float(recall.mean()),'macro_f1':float(f1.mean()),
            'per_class':{name:{'precision':float(p),'recall':float(r),'f1':float(f),'support':int(n)} for name,p,r,f,n in zip(classes,precision,recall,f1,support)},'confusion_matrix':matrix.tolist()}

def complexity(model):
    layers=[*model.specs,model.output_spec]
    weights=sum(s.weight_count for s in layers); biases=sum(s.bias_count for s in layers)
    rec=sum(s.outgoing**2 for s in layers if s.recurrent)
    parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
    lif=layers if model.output_lif is not None else layers[:-1]
    neurons=sum(s.outgoing for s in lif); updates=sum(s.steps*s.outgoing for s in lif)
    history_bits=sum(s.incoming*s.history for s in layers); rec_bits=sum(s.outgoing for s in layers if s.recurrent)
    rec_ops=sum(s.steps*s.outgoing**2 for s in layers if s.recurrent)
    dense=sum(s.steps*s.weight_count for s in layers)+rec_ops
    fused_macs=sum(s.steps*s.intermediate*s.outgoing for s in layers)
    input_steps=model.steps; enc=12*(input_steps//model.config['steps_per_sample'])+36*input_steps
    clock=dense+5*updates+model.output_spec.steps*model.output_spec.outgoing+enc
    stored=weights+biases+rec; state=2*neurons+4*model.output_spec.outgoing+math.ceil(rec_bits/8)
    history=math.ceil(history_bits/8)
    return {'parameters':parameters,'neurons':neurons,'hidden_layers':len(model.specs),'hidden_widths':[s.outgoing for s in model.specs],
            'conv_channels':[s.outgoing for s in model.specs if s.kind in ('conv','depthwise','separable')],
            'kernel_sizes':[s.kernel for s in model.specs if s.kernel>1],'receptive_field_steps':model.field,
            'receptive_field_imu_samples':model.field/model.config['steps_per_sample'],'receptive_field_seconds':model.field*model.dt_ms/1000,
            'layer_steps':[s.steps for s in layers],'weight_bytes_int8':stored,'weight_bytes_int16':2*stored,
            'neuron_constant_bytes_int16':4*len(lif),'neuron_state_bytes':state,'conv_history_bytes':history,'persistent_state_bytes':state+history,
            'recurrent_weights':rec,'recurrent_weight_bytes_int16':2*rec,'recurrent_ops_per_window':rec_ops,
            'dense_synaptic_ops_per_window':dense,'fused_pointwise_dense_macs_per_window':fused_macs,
            'membrane_updates_per_window':updates,'encoder_ops_per_window':enc,'clock_driven_ops_per_window':clock,'clock_driven_ops_per_step':clock/input_steps}

def _potential_accumulations(inputs,spec):
    per_step=inputs.sum(-1)
    if spec.kernel!=1 or spec.stride!=1:
        kernel=inputs.new_ones((1,1,spec.kernel))
        per_step=F.conv1d(F.pad(per_step[:,None,:],(spec.history,0)),kernel,stride=spec.stride,dilation=spec.dilation)
    fanout=spec.intermediate//spec.incoming if spec.intermediate else spec.outgoing//spec.groups
    return per_step.reshape(len(inputs),-1).sum(1)*fanout

class Activity:
    def __init__(self,model,classes,device):
        self.model,self.classes=model,classes
        self.windows=torch.zeros(len(classes),device=device)
        self.sums=torch.zeros((len(classes),len(model.specs)+3),dtype=torch.float64,device=device)
        self.alive=[torch.zeros(s.outgoing,dtype=torch.bool,device=device) for s in model.specs]
    def add(self,spikes,hidden,labels,saturated):
        one_hot=F.one_hot(labels,len(self.classes)); self.windows+=one_hot.sum(0)
        counts=[spikes.sum(dim=(1,2))]; events=torch.zeros_like(counts[0])
        for i,(layer,emitted) in enumerate(zip(self.model.specs,hidden)):
            events+=_potential_accumulations(spikes,layer)
            if layer.recurrent: events+=emitted[:,:-1].sum(dim=(1,2))*layer.outgoing
            counts.append(emitted.sum(dim=(1,2))); self.alive[i]|=emitted.bool().any(dim=(0,1)); spikes=emitted
        events+=_potential_accumulations(spikes,self.model.output_spec)
        counts.extend((saturated,events)); self.sums+=one_hot.T.double()@torch.stack(counts,dim=1).double()
    def report(self):
        counts=self.windows.cpu().numpy(); totals=self.sums.cpu().numpy()
        capacities=[s.steps*s.outgoing for s in self.model.specs]; input_capacity=12*self.model.steps
        original_values=6*self.model.steps/self.model.config['steps_per_sample']
        def summarize(values,windows):
            rates=values/max(windows,1); hidden=rates[1:-2]
            return {'input_spikes_per_window':float(rates[0]),'input_firing_rate':float(rates[0]/input_capacity),'input_spike_sparsity':float(1-rates[0]/input_capacity),
                    'hidden_spikes_per_window':hidden.tolist(),'hidden_firing_rate':(hidden/capacities).tolist(),'hidden_spike_sparsity':(1-hidden/capacities).tolist(),
                    'encoding_saturation_pct':float(100*rates[-2]/original_values),'potential_event_synaptic_accumulations_per_window':float(rates[-1]),
                    'fused_pointwise_dense_macs_per_window':float(sum(s.steps*s.intermediate*s.outgoing for s in self.model.specs))}
        result=summarize(totals.sum(0),counts.sum()); result['dead_neurons']=[int((~mask).sum().cpu()) for mask in self.alive]
        result['by_class']={name:summarize(totals[i],counts[i]) for i,name in enumerate(self.classes)}
        active=np.array([name!='idle' for name in self.classes]); result['active_gestures']=summarize(totals[active].sum(0),counts[active].sum()); result['idle']=result['by_class']['idle']
        return result
