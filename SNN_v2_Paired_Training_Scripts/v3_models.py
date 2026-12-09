"""V3-only causal SNN; does not change models.py or old checkpoints."""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, distance, slope):
        ctx.save_for_backward(distance)
        ctx.slope = slope
        return (distance >= 0).to(distance.dtype)

    @staticmethod
    def backward(ctx, grad):
        (distance,) = ctx.saved_tensors
        return grad / (1 + ctx.slope * distance.abs()).square(), None


class LIF(nn.Module):
    def __init__(self, width, dt_ms, config, recurrent=False):
        super().__init__()
        self.width, self.dt_ms = width, dt_ms
        self.reset = config['reset']
        self.slope = float(config['surrogate_slope'])
        if self.slope <= 0 or self.reset not in ('zero', 'subtract'):
            raise ValueError('Invalid surrogate slope/reset')
        self.decay_mode = config['decay_mode']
        self.threshold_mode = config['threshold_mode']
        if self.decay_mode not in ('fixed', 'per_layer', 'per_neuron') or self.threshold_mode not in ('fixed', 'per_layer', 'per_neuron'):
            raise ValueError('Invalid neuron parameter mode')
        beta = math.exp(-dt_ms / float(config['tau_ms']))
        threshold = float(config['threshold'])
        if not 0 < beta < 1 or not .05 < threshold < 4:
            raise ValueError('Invalid initial decay/threshold')
        def shape(mode):
            return (width,) if mode == 'per_neuron' else ()
        if self.decay_mode == 'fixed':
            self.register_buffer('fixed_beta', torch.tensor(beta))
        else:
            beta = min(max(beta, 1e-6), 1-1e-6)
            self.beta_parameter = nn.Parameter(torch.full(shape(self.decay_mode), math.log(beta/(1-beta))))
        if self.threshold_mode == 'fixed':
            self.register_buffer('fixed_threshold', torch.tensor(threshold))
        else:
            ratio = (threshold-.05)/3.95
            self.threshold_parameter = nn.Parameter(torch.full(shape(self.threshold_mode), math.log(ratio/(1-ratio))))
        self.recurrent = nn.Linear(width, width, bias=False) if recurrent else None

    def constants(self):
        beta = self.beta_parameter.sigmoid() if hasattr(self, 'beta_parameter') else self.fixed_beta
        th = .05+3.95*self.threshold_parameter.sigmoid() if hasattr(self, 'threshold_parameter') else self.fixed_threshold
        return beta, th

    def step(self, drive, state=None):
        potential, prev = state if state is not None else (torch.zeros_like(drive), torch.zeros_like(drive))
        beta, threshold = self.constants()
        if self.recurrent is not None:
            drive = drive + self.recurrent(prev)
        pre_reset = beta * potential + drive
        spike = Spike.apply(pre_reset-threshold, self.slope)
        potential = pre_reset-threshold*spike.detach() if self.reset=='subtract' else pre_reset*(1-spike.detach())
        return spike, (potential, spike)

    def forward(self, drive):
        beta, threshold = self.constants()
        potential = torch.zeros_like(drive[:, 0]); spike = torch.zeros_like(potential)
        trace = []
        for current in drive.unbind(dim=1):
            if self.recurrent is not None:
                current = current + self.recurrent(spike)
            potential = beta * potential + current
            spike = Spike.apply(potential-threshold, self.slope)
            trace.append(spike)
            potential = potential-threshold*spike.detach() if self.reset=='subtract' else potential*(1-spike.detach())
        return torch.stack(trace, dim=1)


class Separable(nn.Module):
    def __init__(self, incoming, intermediate, outgoing, kernel, dilation, stride):
        super().__init__()
        self.depthwise = nn.Conv1d(incoming, intermediate, kernel, stride=stride, dilation=dilation, groups=incoming)
        self.pointwise = nn.Conv1d(intermediate, outgoing, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


@dataclass(frozen=True)
class Spec:
    kind: str
    incoming: int
    outgoing: int
    steps: int
    kernel: int = 1
    dilation: int = 1
    stride: int = 1
    groups: int = 1
    intermediate: int = 0
    recurrent: bool = False

    @property
    def history(self):
        return (self.kernel-1)*self.dilation

    @property
    def weights(self):
        if self.intermediate:
            return self.intermediate*(self.kernel+self.outgoing)
        return self.incoming*self.outgoing*self.kernel//self.groups


class SNN(nn.Module):
    def __init__(self, config, window, rate, num_classes=5):
        super().__init__()
        self.config = dict(config)
        self.steps = int(window)*int(config['steps_per_sample'])
        self.dt_ms = 1000/(rate*config['steps_per_sample'])
        self.input_channels = 6 if config['encoding']=='direct' else 12
        if config['encoding'] not in ('direct', 'accumulator'):
            raise ValueError('Unknown encoding')
        incoming, steps, jump = self.input_channels, self.steps, 1
        self.specs = []
        self.transforms, self.neurons, self.norms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        blocks = []
        for block in config['layers']:
            if block['type']=='separable_spike':
                blocks.extend(({**block,'type':'depthwise'}, {**block,'type':'pointwise','kernel':1,'stride':1,'dilation':1}))
            else:
                blocks.append(block)
        if not blocks:
            raise ValueError('At least one hidden block required')
        if config['readout']=='recurrent_lif':
            blocks.append({'type':'recurrent', 'width':int(config['readout_width'])})
        bn_mode = config['batch_norm']
        if bn_mode is not False and bn_mode is not True and bn_mode != 'first_conv':
            raise ValueError(f'Unsupported batch_norm mode: {bn_mode!r}')
        first_conv_pending = bn_mode == 'first_conv'
        for block in blocks:
            kind = block['type']; width = block.get('width', incoming)
            if kind not in ('conv','depthwise','separable','pointwise','fc','recurrent'):
                raise ValueError(f'Unsupported block {kind}')
            temporal = kind in ('conv','depthwise','separable')
            kernel,dilation,stride = (int(block.get(k,1)) if temporal else 1 for k in ('kernel','dilation','stride'))
            groups, intermediate = 1, 0
            if kind=='depthwise':
                groups = incoming; width = incoming*block.get('multiplier',1)
                transform = nn.Conv1d(incoming,width,kernel,stride=stride,dilation=dilation,groups=groups)
            elif kind=='separable':
                intermediate = incoming*block.get('multiplier',1)
                transform = Separable(incoming,intermediate,width,kernel,dilation,stride)
            elif kind=='conv':
                transform = nn.Conv1d(incoming,width,kernel,stride=stride,dilation=dilation)
            else:
                transform = nn.Linear(incoming,width)
            steps = (steps+stride-1)//stride; jump *= stride
            recurrent = kind=='recurrent'
            self.specs.append(Spec(kind,incoming,width,steps,kernel,dilation,stride,groups,intermediate,recurrent))
            self.transforms.append(transform)
            self.neurons.append(LIF(width,self.dt_ms*jump,{**config,**block.get('neuron',{})},recurrent))
            normalize = bn_mode is True or (first_conv_pending and temporal)
            self.norms.append(nn.BatchNorm1d(width) if normalize else nn.Identity())
            if temporal:
                first_conv_pending = False
            incoming = width
        self.output = nn.Linear(incoming,num_classes)
        self.output_steps = steps
        self.dropout = nn.Dropout(config['dropout'])
        if config['readout']=='leaky_integrator':
            initial = math.exp(-self.dt_ms*jump/config['tau_ms'])
            self.readout_decay = nn.Parameter(torch.full((num_classes,),math.log(initial/(1-initial))))
        elif config['readout'] not in ('integrator','recurrent_lif'):
            raise ValueError('Unsupported V3 readout')

    def forward(self, x):
        if x.ndim!=3 or x.shape[-1]!=self.input_channels or x.shape[1]!=self.steps:
            raise ValueError(f'Expected [batch,{self.steps},{self.input_channels}], got {tuple(x.shape)}')
        hidden=[]
        for transform,neuron,norm,spec in zip(self.transforms,self.neurons,self.norms,self.specs):
            if isinstance(transform,(nn.Conv1d,Separable)):
                drive=transform(F.pad(x.transpose(1,2),(spec.history,0))).transpose(1,2)
            else:
                drive=transform(x)
            drive=norm(drive.transpose(1,2)).transpose(1,2)
            x=neuron(drive); hidden.append(x); x=self.dropout(x)
        drive=self.output(x)
        if self.config['readout']=='leaky_integrator':
            # Normalized exponentially weighted average; state and mass can stream.
            beta=self.readout_decay.sigmoid(); acc=torch.zeros_like(drive[:,0]); mass=torch.zeros_like(beta)
            for current in drive.unbind(dim=1):
                acc=beta*acc+current; mass=beta*mass+1
            return acc/mass,hidden
        return drive.mean(dim=1),hidden

    def neuron_constants(self):
        def val(x): return x.detach().cpu().tolist()
        result=[]
        for n in self.neurons:
            beta,threshold=n.constants()
            tau=-n.dt_ms/torch.log(beta.detach().clamp(1e-7,1-1e-7))
            result.append({'beta':val(beta),'threshold':val(threshold),'tau_ms':val(tau),'dt_ms':n.dt_ms,'reset':n.reset})
        return {'lif':result,'readout_beta':val(self.readout_decay.sigmoid()) if hasattr(self,'readout_decay') else None}

    def complexity(self):
        """Dense worst-case slots, not measured FPGA cost. No fake spikes for direct input."""
        macs=0; binary=0; updates=0; history_bits=0; rec_bits=0; weights=0; biases=0
        for i,s in enumerate(self.specs):
            direct=i==0 and self.config['encoding']=='direct'
            fused=s.intermediate*s.outgoing if s.intermediate else 0
            first=s.weights-fused
            macs+=s.steps*(fused+(first if direct else 0))
            binary+=s.steps*(0 if direct else first)
            if s.recurrent:
                binary+=s.steps*s.outgoing**2; weights+=s.outgoing**2; rec_bits+=s.outgoing
            weights+=s.weights; biases+=s.outgoing+s.intermediate
            history_bits+=s.history*s.incoming*(16 if direct else 1)
            updates+=s.steps*s.outgoing
        out_weights=self.output.weight.numel(); out_bias=self.output.bias.numel()
        binary+=self.output_steps*out_weights; weights+=out_weights; biases+=out_bias
        const=sum(n.constants()[0].numel()+n.constants()[1].numel() for n in self.neurons)
        extra=self.output.out_features if hasattr(self,'readout_decay') else 0
        const+=extra
        neurons=sum(s.outgoing for s in self.specs)
        return {'parameters':sum(p.numel() for p in self.parameters() if p.requires_grad),
                'neurons':neurons,'hidden_widths':[s.outgoing for s in self.specs],
                'layer_steps':[s.steps for s in self.specs], 'input_steps':self.steps,
                'binary_weight_slots_per_window':binary,'dense_macs_per_window':macs,
                'membrane_updates_per_window':updates,'readout_decay_updates_per_window':extra*self.output_steps,
                'weight_bytes_int16':2*(weights+biases),'neuron_constant_bytes_int16':2*const,
                'conv_history_bytes':math.ceil(history_bits/8),'recurrent_spike_state_bytes':math.ceil(rec_bits/8),
                'membrane_state_bytes_assuming_int16':2*neurons,
                'bn_trainable_parameters':sum(p.numel() for n in self.norms for p in n.parameters()),
                'readout_accumulators':self.output.out_features*(2 if extra else 1)}


def fold_batch_norm(model):
    """In-place eval-only folding; save config/state separately for folded deployment."""
    if model.training:
        raise ValueError('Call eval() before folding BN')
    with torch.no_grad():
        for i,(transform,norm) in enumerate(zip(model.transforms,model.norms)):
            if not isinstance(norm,nn.BatchNorm1d): continue
            affine=transform.pointwise if isinstance(transform,Separable) else transform
            scale=norm.weight/torch.sqrt(norm.running_var+norm.eps)
            affine.weight.mul_(scale.reshape(-1,*([1]*(affine.weight.ndim-1))))
            affine.bias.copy_(scale*(affine.bias-norm.running_mean)+norm.bias)
            model.norms[i]=nn.Identity()
    model.config['batch_norm']=False
    return model
