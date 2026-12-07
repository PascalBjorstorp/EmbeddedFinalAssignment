function [summary, axisStats, timingFig, distributionFig, events] = analyzeIMURecordings(inputPath, preset)
% Plot sampling intervals and the six axis distributions from rate-test CSVs.
% By default, use Data/idle and show distributions for the newest capture.
% Pass a CSV path to analyze one recording, or a folder and preset (0–7)
% to show distributions for that preset's newest single-setting recording.

if nargin < 1
    inputPath = fullfile(fileparts(mfilename('fullpath')), '..', 'Data', 'idle');
end
[summary, timingFig, events] = plotSamplingIntervals(inputPath);

if nargin < 2
    [~, order] = sort(summary.File);
    selected = summary(order(end), :);
else
    selected = summary(summary.Preset == preset, :);
    if isempty(selected)
        error('No usable rate-test CSV for preset %g.', preset);
    end
end

csvPath = inputPath;
if isfolder(inputPath)
    csvPath = fullfile(inputPath, selected.File);
end
capture = readtable(csvPath);
[axisStats, distributionFig] = plotDistributions(capture, selected);
disp(axisStats);
end


function [axisStats, fig] = plotDistributions(capture, selected)
channels = ["ax", "ay", "az", "gx", "gy", "gz"];
axisLabels = ["Acceleration X", "Acceleration Y", "Acceleration Z", ...
    "Gyroscope X", "Gyroscope Y", "Gyroscope Z"];
units = [repmat("m/s^2", 1, 3), repmat("deg/s", 1, 3)];
% Sensitivities for ±4 g and ±250 deg/s, as used in DataVisualizer.py.
scale = [repmat(0.000122 * 9.80665, 1, 3), repmat(0.00875, 1, 3)];
counts = double(capture{:, cellstr(channels)});
data = counts .* scale;
data(~isfinite(data)) = NaN;
samples = sum(~isnan(data), 1);
means = mean(data, 1, 'omitnan');
variances = var(data, 0, 1, 'omitnan');
deviations = sqrt(variances);
axisStats = table(channels', units', samples', means', deviations', variances', ...
    'VariableNames', {'Axis', 'Unit', 'Samples', 'Mean', 'StdDev', 'Variance'});

fig = figure('Name', 'IMU axis distributions', 'Position', [80 80 1280 700]);
if isprop(fig, 'Theme')
    fig.Theme = 'light';
end
fig.Color = 'white';
layout = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
title(layout, sprintf('IMU axis distributions   |   %g Hz %s', ...
    selected.NominalHz, selected.Mode), 'FontWeight', 'bold');
subtitle(layout, selected.File, 'Interpreter', 'none');
ylabel(layout, 'Probability density');
legendHandles = gobjects(0);

for i = 1:numel(channels)
    ax = nexttile(layout);
    title(ax, axisLabels(i));
    xlabel(ax, units(i));
    if samples(i) == 0
        subtitle(ax, 'No finite samples');
        continue;
    end

    valid = ~isnan(data(:, i));
    values = data(valid, i);
    raw = counts(valid, i);
    mu = means(i);
    sigma = deviations(i);
    % Round Scott's bin width up to whole counts and put edges between counts.
    binWidth = max(1, ceil(3.49 * sigma / (nthroot(samples(i), 3) * scale(i))));
    firstEdge = min(raw) - 0.5;
    binCount = ceil((max(raw) + 0.5 - firstEdge) / binWidth);
    edges = (firstEdge + (0:binCount) * binWidth) * scale(i);
    hold(ax, 'on');
    bars = histogram(ax, values, 'Normalization', 'pdf', 'BinEdges', edges, ...
        'FaceColor', [0.20 0.53 0.76], 'EdgeColor', 'none', 'FaceAlpha', 0.65, ...
        'DisplayName', 'Measured samples');
    fit = gobjects(0);
    if sigma > 0
        x = linspace(mu - 4 * sigma, mu + 4 * sigma, 300);
        density = exp(-0.5 * ((x - mu) / sigma).^2) / (sigma * sqrt(2 * pi));
        fit = plot(ax, x, density, 'Color', [0.70 0.22 0.14], ...
            'LineWidth', 1.8, 'DisplayName', 'Gaussian fit');
    end
    center = xline(ax, mu, '--', 'Color', [0.18 0.22 0.30], ...
        'LineWidth', 1.3, 'DisplayName', 'Sample mean');
    subtitle(ax, sprintf('Mean %.4g   |   SD %.4g   |   Variance %.4g', ...
        mu, sigma, variances(i)));
    grid(ax, 'on');
    ax.GridAlpha = 0.14;
    ax.TickDir = 'out';
    if isempty(legendHandles) || (numel(legendHandles) == 2 && ~isempty(fit))
        legendHandles = [bars, fit, center];
    end
end

if ~isempty(legendHandles)
    key = legend(legendHandles, 'Orientation', 'horizontal', 'Box', 'off');
    key.Layout.Tile = 'south';
end
end
