function [summary, fig, events] = plotSamplingIntervals(inputPath)
% Plot timed IMU captures from a folder or a single rate-test CSV.
% With no input, use the newest single-setting capture per preset in Data/idle.
% summary contains per-capture timing and packet counts. events locates anomalies.

if nargin == 0
    inputPath = fullfile(fileparts(mfilename('fullpath')), '..', 'Data', 'idle');
end
if isfolder(inputPath)
    files = dir(fullfile(inputPath, '*.csv'));
elseif isfile(inputPath)
    files = dir(inputPath);
else
    error('Capture path does not exist: %s', inputPath);
end

% Recorder filenames include the capture date and time.
[~, order] = sort({files.name});
files = files(order);
modeNames = ["Low-power", "Normal", "High-performance"];
required = ["preset", "odr_hz", "mode", "sample_index", "timestamp_us", "time_s"];
captures = cell(1, 8);

for i = 1:numel(files)
    file = files(i);
    capture = readtable(fullfile(file.folder, file.name));
    if height(capture) < 2 || ~all(ismember(required, capture.Properties.VariableNames))
        continue;
    end

    settings = unique(capture{:, {'preset', 'odr_hz', 'mode'}}, 'rows');
    if size(settings, 1) ~= 1
        fprintf('Skipped capture with multiple settings: %s\n', file.name);
        continue;
    end
    preset = settings(1);
    odr = settings(2);
    mode = settings(3);
    if ~ismember(preset, 0:7) || ~ismember(mode, 0:2) || ~isfinite(odr) || odr <= 0
        fprintf('Skipped capture with invalid settings: %s\n', file.name);
        continue;
    end

    result = analyzeCapture(capture, file.name, preset, odr, modeNames(mode + 1));
    if ~isempty(result)
        captures{preset + 1} = result;
    end
end

captures = captures(~cellfun(@isempty, captures));
if isempty(captures)
    error('No single-setting rate-test CSVs with usable timestamps in %s.', inputPath);
end
captures = [captures{:}];

summary = struct2table([captures.metrics]);
events = vertcat(captures.events);
disp(summary(:, {'Preset', 'Mode', 'NominalHz', 'Samples', 'NominalMs', ...
    'MeanFpgaMs', 'MeasuredHz', 'MeanReceiveMs', 'MissingIDs', ...
    'RepeatedIDs', 'LongIntervals', 'ShortIntervals', 'Discontinuities'}));

fig = figure('Name', 'IMU sampling intervals', 'Position', [60 50 1400 1080]);
if isprop(fig, 'Theme')
    fig.Theme = 'light';
end
fig.Color = 'white';
columns = min(2, numel(captures));
layout = tiledlayout(fig, ceil(numel(captures) / columns), columns, ...
    'TileSpacing', 'compact', 'Padding', 'compact');
title(layout, 'IMU sampling intervals', 'FontSize', 18, 'FontWeight', 'bold');
subtitle(layout, 'FPGA timestamps and sample IDs');
xlabel(layout, 'Received sample number at the end of each interval');
ylabel(layout, 'Interval (ms)');

for i = 1:numel(captures)
    ax = nexttile(layout);
    handles = plotCapture(ax, captures(i));
    if i == 1
        key = legend(ax, handles, 'Orientation', 'horizontal', 'Box', 'off');
        key.Layout.Tile = 'south';
    end
end
end


function result = analyzeCapture(capture, filename, preset, odr, mode)
% Differences use unsigned 32-bit arithmetic to preserve true counter wraps.
counterRange = 2^32;
ids = double(capture.sample_index);
idStep = mod(diff(ids), counterRange);
intervalMs = mod(diff(double(capture.timestamp_us)), counterRange) / 1000;
nominalMs = 1000 / odr;
discontinuity = idStep >= counterRange / 2 | intervalMs >= counterRange / 2000;
duplicate = idStep == 0 & ~discontinuity;
missing = idStep > 1 & ~discontinuity;
regularID = idStep == 1 & ~discontinuity;
long = regularID & intervalMs > 1.5 * nominalMs;
short = regularID & intervalMs < 0.9 * nominalMs;

intervalMs(discontinuity) = NaN;
measured = intervalMs(~duplicate & isfinite(intervalMs));
if isempty(measured) || mean(measured) <= 0
    result = [];
    return;
end

missingCount = zeros(size(idStep));
missingCount(missing) = idStep(missing) - 1;
sampleNumber = (2:height(capture))';
eventType = strings(size(idStep));
eventType(discontinuity) = "Counter discontinuity";
eventType(duplicate) = "Repeated ID";
eventType(missing) = "Missing ID";
eventType(long) = "Long interval with consecutive IDs";
eventType(short) = "Short interval with consecutive IDs";
flagged = eventType ~= "";

metrics = struct('Preset', preset, 'Mode', mode, 'NominalHz', odr, ...
    'Samples', height(capture), 'NominalMs', nominalMs, ...
    'MeanFpgaMs', mean(measured), 'MeasuredHz', 1000 / mean(measured), ...
    'MeanReceiveMs', mean(diff(capture.time_s)) * 1000, ...
    'MissingIDs', sum(missingCount), 'RepeatedIDs', nnz(duplicate), ...
    'LongIntervals', nnz(long), 'ShortIntervals', nnz(short), ...
    'Discontinuities', nnz(discontinuity), 'File', string(filename));

result.metrics = metrics;
result.intervals = intervalMs;
result.sampleNumber = sampleNumber;
result.missing = missing;
result.long = long;
result.short = short;
result.events = table(repmat(string(filename), nnz(flagged), 1), ...
    repmat(preset, nnz(flagged), 1), sampleNumber(flagged), ids(sampleNumber(flagged) - 1), ...
    ids(sampleNumber(flagged)), intervalMs(flagged), missingCount(flagged), eventType(flagged), ...
    'VariableNames', {'File', 'Preset', 'SampleRow', 'PreviousID', 'SampleID', ...
        'IntervalMs', 'MissingIDs', 'Event'});
end


function handles = plotCapture(ax, capture)
m = capture.metrics;
x = capture.sampleNumber;
y = capture.intervals;

hold(ax, 'on');
expected = yline(ax, m.NominalMs, '--', 'Color', [0.20 0.37 0.71], ...
    'LineWidth', 1.25, 'DisplayName', 'Nominal');
measured = plot(ax, x, y, 'Color', [0.06 0.49 0.39], ...
    'LineWidth', 1.2, 'DisplayName', 'Measured interval');
average = yline(ax, m.MeanFpgaMs, ':', 'Color', [0.37 0.22 0.57], ...
    'LineWidth', 1.4, 'DisplayName', 'Measured mean');
% A NaN keeps each marker in the legend when no event occurs in this tile.
missing = plot(ax, [NaN; x(capture.missing)], [NaN; y(capture.missing)], 'o', ...
    'Color', [0.73 0.13 0.23], 'MarkerFaceColor', [0.73 0.13 0.23], ...
    'DisplayName', 'Missing ID');
long = plot(ax, [NaN; x(capture.long)], [NaN; y(capture.long)], '^', ...
    'Color', [0.76 0.35 0.03], 'MarkerFaceColor', [0.76 0.35 0.03], ...
    'DisplayName', 'Long interval (>1.5x nominal)');
short = plot(ax, [NaN; x(capture.short)], [NaN; y(capture.short)], 'v', ...
    'Color', [0.37 0.22 0.57], 'MarkerFaceColor', [0.37 0.22 0.57], ...
    'DisplayName', 'Short interval (<0.9x nominal)');

title(ax, sprintf('%g Hz  |  %s', m.NominalHz, m.Mode));
subtitle(ax, sprintf('Mean %.3f ms  |  %.2f Hz  |  %d missing IDs', ...
    m.MeanFpgaMs, m.MeasuredHz, m.MissingIDs));
xlim(ax, [1, m.Samples]);
ylim(ax, [0, 1.15 * max([m.NominalMs; y(isfinite(y))])]);
grid(ax, 'on');
ax.GridAlpha = 0.14;
ax.TickDir = 'out';
handles = [expected, measured, average, missing, long, short];
end
