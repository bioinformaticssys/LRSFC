# LRSFC-Multi-Omics Cancer Subtyping via Joint Low-Rank Representation Learning and Similarity Fusion Clustering

Low-rank representation and similarity fusion clustering for multi-omics data.
All MATLAB functions are in `main_LRSFC.m`.

## Run the demo

Requires MATLAB and Statistics and Machine Learning Toolbox. Tested with MATLAB R2025a on Windows.

Extract the archive and set the MATLAB current folder to the directory containing
`main_LRSFC.m`. The two files in `sample_data/` contain the same 215 samples:
`data1.mat` has 1,305 features and `data2.mat` has 534.

```matlab
% Read both views and create a new results folder
inputFolder = fullfile(pwd, 'sample_data');
outputFolder = [];

% Demo settings
lambda = 32;
C = 4;
seed = 20261218;

% Standardize each feature and cluster the samples
[labels, F, info, folder] = main_LRSFC( ...
    inputFolder, outputFolder, lambda, C, seed, true);

disp('Cluster assignments in sample order:');
disp(labels);
disp('Number of samples in each cluster:');
disp(accumarray(labels, 1));
fprintf('Iterations: %d\n', info.iterations);
fprintf('Output directory: %s\n', folder);
```

The reference run converged in 90 iterations with cluster sizes **87, 68, 33 and 27**.
Cluster IDs may vary. To run the same demo with the default settings, use:

```matlab
main_LRSFC()
```

## Use your own data

Replace `inputFolder` with your folder and set `lambda` and `C` for your data.
Save one numeric matrix per MAT file, with features in rows and the same samples
in the same column order across views. Change `true` to `false` if your data
are already standardized.

## Results

Use `[]` to create a fresh subfolder under `Results/`, or specify a new output
directory. The returned `folder` contains:

| File | Contents |
|---|---|
| `LRSFC_clustering.txt` | Cluster ID for each sample in input order |
| `LRSFC_features.txt` | Spectral embedding F before row normalization |
| `fit.mat` | Labels, embeddings, similarity matrices and diagnostics |

Check `info.converged` before interpreting the results. If the fused matrix
is zero, `info.degenerate` is true, labels are empty and no clustering file is written.
