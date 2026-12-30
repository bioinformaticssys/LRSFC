function [labels, F, info, outputFolder] = main_LRSFC(inputData, outputFolder, lambda, C, seed, standardize)
%MAIN_LRSFC Low-rank representation and similarity fusion clustering.
%   main_LRSFC() runs the bundled two-view example.
%   [labels,F,info,folder] = main_LRSFC(data, [], lambda, C, seed, standardize)
%   data: folder of MAT files, MAT file with cell vector X, or a cell vector.
%   Each view is features by samples, with identical sample order.
%   Optional defaults: seed = 20261218, standardize = true.
%   Pass false for pre-standardized views. Use [] for a fresh output path.
%   A zero graph yields empty labels and info.degenerate = true.
%   The saved fit.mat includes the unnormalized F and the row-normalized Fnorm.

if nargin == 0
    inputData = fullfile(fileparts(mfilename('fullpath')), 'sample_data');
    outputFolder = [];
    lambda = 32;
    C = 4;
else
    narginchk(4, 6);
end
if nargin < 5 || isempty(seed)
    seed = 20261218;
end
if nargin < 6
    standardize = true;
end
validateattributes(standardize, {'logical'}, {'scalar'}, mfilename, 'standardize');
assert(exist('kmeans', 'file') == 2, ...
    'Install the Statistics and Machine Learning Toolbox to use kmeans.');
if ~isempty(outputFolder)
    assert(~isfolder(outputFolder) && ~isfile(outputFolder), ...
        'Choose a new output directory to avoid overwriting a previous run.');
end
[raw, viewNames] = read_views(inputData);
X = prepare_views(raw, standardize);
for v = 1:numel(X)
    fprintf('View %d: %s (%d features, %d samples)\n', ...
        v, viewNames{v}, size(X{v}, 1), size(X{v}, 2));
end
[labels, F, info, Z, Fnorm] = lrsfc_fit(X, lambda, C, seed);
outputFolder = new_output(outputFolder);
G = zeros(size(Z{1}));
for v = 1:numel(Z)
    G = Z{v} + G;
end
info.standardize = standardize;
save(fullfile(outputFolder, 'fit.mat'), 'labels','F','Fnorm','G','Z','info','viewNames', '-v7');
if ~info.degenerate
    writematrix(labels, fullfile(outputFolder, 'LRSFC_clustering.txt'), 'Delimiter','tab');
end
writematrix(F, fullfile(outputFolder, 'LRSFC_features.txt'), 'Delimiter','tab');
fprintf('lambda = %g, C = %d, seed = %d, iterations = %d\n', lambda, C, seed, info.iterations);
if info.degenerate
    fprintf('Zero fused graph. No partition returned.\n');
else
    fprintf('Cluster sizes: %s\n', mat2str(accumarray(labels, 1, [C 1])'));
end
fprintf('Results: %s\n', outputFolder);
end

function [raw, viewNames] = read_views(data)
if iscell(data)
    raw = data;
else
    assert(ischar(data) || (isstring(data) && isscalar(data)), ...
        'Expected a cell vector or a path to a folder or MAT file.');
    if isfolder(data)
        files = dir(fullfile(data, '*.mat'));
        files = files(~[files.isdir]);
        assert(~isempty(files), 'No MAT files in %s.', data);
        viewNames = sort({files.name});
        raw = cell(numel(files), 1);
        for v = 1:numel(files)
            file = fullfile(data, viewNames{v});
            entry = load(file, '-mat');
            names = fieldnames(entry);
            assert(isscalar(names) && ~iscell(entry.(names{1})), ...
                'Expected one matrix per file. For a cell X, pass the MAT file path: %s', file);
            raw{v} = entry.(names{1});
        end
        return
    end
    assert(isfile(data), 'Input path does not exist: %s', data);
    entry = load(data, '-mat', 'X');
    assert(isfield(entry, 'X'), 'The MAT file must contain a cell vector named X.');
    raw = entry.X;
end
validateattributes(raw, {'cell'}, {'vector','nonempty'}, mfilename, 'X');
viewNames = arrayfun(@(v) sprintf('X{%d}',v), 1:numel(raw), 'UniformOutput', false);
end

function X = prepare_views(raw, standardize)
%PREPARE_VIEWS Center and scale each feature across samples (N-1).
%   A constant feature becomes zero. No missing values are imputed.
validateattributes(raw, {'cell'}, {'vector','nonempty'});
X = cell(numel(raw), 1);
n = size(raw{1}, 2);
assert(n >= 2, 'At least two samples are required.');
for v = 1:numel(raw)
    validateattributes(raw{v}, {'numeric','logical'}, ...
        {'nonempty','2d','real','finite','ncols',n}, mfilename, sprintf('raw{%d}', v));
    if ~standardize
        X{v} = double(raw{v});
        continue
    end
    % Transpose first to preserve the summation order of the study code.
    x = double(raw{v}).';
    centered = x - sum(x, 1) ./ n;
    scale = sqrt(sum(centered.^2, 1) ./ (n - 1));
    scale(scale == 0) = eps;
    X{v} = (centered ./ scale).';
end
end

function [labels, F, info, Z, Fnorm] = lrsfc_fit(X, lambda, C, seed)
%LRSFC_FIT Fit LRSFC to prepared views and discretize the embedding.
%   The caller's random stream is restored even if fitting fails.
validateattributes(seed, {'numeric'}, {'scalar','integer','nonnegative','<=',2^32-1});
savedState = rng;
cleanup = onCleanup(@() rng(savedState));
rng(double(seed), 'twister');
[~, F, Z, info] = LRSFC(X, lambda, C);
if ~info.converged
    warning('LRSFC:IterationLimit', 'Iteration limit reached. Check info.residuals.');
end
info.seed = seed;
info.lambda = lambda;
info.C = C;
info.degenerate = info.fusionNorm == 0;
if info.degenerate
    % A zero matrix has no distinguished leading eigenspace.
    labels = [];
    Fnorm = [];
    info.sse = NaN;
    return
end
Fnorm = bsxfun(@rdivide, F, sum(F.^2, 2).^0.5 + eps);
[labels, ~, sumd] = kmeans(Fnorm, C, 'MaxIter', 1000, ...
    'Replicates', 100, 'EmptyAction', 'singleton');
assert(numel(unique(labels)) == C, 'K-means returned fewer than C groups.');
info.sse = sum(sumd);
end

function [W, F, Z, info] = LRSFC(X, lambda, C)
%LRSFC Joint low-rank representation and similarity fusion clustering.
%   X is a cell vector of preprocessed feature-by-sample matrices with
%   identical sample order. This solver does not standardize its inputs.
%   W contains fixed view weights, F the N-by-C spectral embedding and
%   Z the view-specific similarities. Use lrsfc_fit for discrete labels.

validateattributes(X, {'cell'}, {'vector','nonempty'}, mfilename, 'X');
n = size(X{1}, 2);
K = numel(X);
validateattributes(lambda, {'numeric'}, {'real','scalar','finite','positive'}, mfilename, 'lambda');
validateattributes(C, {'numeric'}, {'scalar','integer','>=',2,'<',n}, mfilename, 'C');
lambda = double(lambda);
C = double(C);
W = ones(K, 1) * (1 / K);
gram = cell(K, 1);
for v = 1:K
    validateattributes(X{v}, {'double','single'}, ...
        {'2d','real','finite','nonempty','ncols',n}, mfilename, sprintf('X{%d}', v));
    view = double(X{v});
    % Keep the multiplication order used by the full-eig experiments.
    gram{v} = (2 * W(v) * view') * view;
end

I = eye(n);
F = zeros(n, C);
Z = repmat({zeros(n)}, K, 1);
J = Z;
S = Z;
dualJ = Z;
dualS = Z;
mu = 0.05;
tolerance = 1e-6;
residuals = zeros(K, 2);

% The experimental loop tested t > 300 AFTER incrementing t.
for iteration = 1:301
    G = zeros(n);
    projector = F * F';
    for v = 1:K
        % Nuclear-norm proximal step and regularized reconstruction solve.
        J{v} = shrink_singular_values(Z{v} + (1/mu) * dualJ{v}, lambda/mu);
        S{v} = (mu * I + gram{v}) \ (mu * Z{v} + dualS{v} + gram{v});
        % Project onto symmetric nonnegative matrices with zero diagonal.
        A = 0.5 * (J{v} + S{v} - (dualJ{v} + dualS{v} - projector) / mu);
        A = A - diag(diag(A));
        Z{v} = max((A + A') / 2, 0);
        G = Z{v} + G;
    end

    % Use the largest algebraic eigenvalues of the fused similarity.
    [V, D] = eig(G);
    [eta, order] = sort(diag(D), 'descend');
    F = V(:, order(1:C));

    for v = 1:K
        dJ = Z{v} - J{v};
        dS = Z{v} - S{v};
        dualJ{v} = dualJ{v} + mu * dJ;
        dualS{v} = dualS{v} + mu * dS;
        residuals(v, :) = [norm(dJ, inf), norm(dS, inf)];
    end
    if max(residuals(:)) < tolerance
        break
    end
    mu = min(1.2 * mu, 1e10);
end

info.iterations = iteration;
info.residuals = max(residuals, [], 1);
info.converged = max(residuals(:)) < tolerance;
info.eigenvalues = eta;
info.fusionNorm = norm(G, 'fro');
info.eigenResidual = norm(G * F - F .* eta(1:C)', 'fro');
end

function Y = shrink_singular_values(A, threshold)
[U, D, V] = svd(A);
n = size(A, 1);
Y = U * spdiags(max(diag(D) - threshold, 0), 0, n, n) * V';
end

function folder = new_output(folder)
% Never merge a new experiment with a previous output directory.
if isempty(folder)
    root = fullfile(fileparts(mfilename('fullpath')), 'Results');
    if ~isfolder(root)
        mkdir(root);
    end
    folder = tempname(root);
end
assert(~isfolder(folder) && ~isfile(folder), ...
    'Output exists. Choose a new folder to preserve previous results: %s', folder);
[ok, message] = mkdir(folder);
assert(ok, '%s', message);
end
