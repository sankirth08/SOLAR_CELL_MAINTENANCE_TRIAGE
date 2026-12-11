This folder is optional. The ELPV data is not copied into the repository.

The CLI accepts the original dataset location directly, for example:

```powershell
python -m src.solarguard.cli inspect --data-root "C:\Users\ADMIN\Downloads\elpv-dataset-master"
```

If you prefer the default `data\raw` path, extract the dataset repository here. The loader finds the matching `src\elpv_dataset\data\images` folder and `labels.csv` automatically. Do not commit the image data; follow the dataset's CC BY-NC-SA 4.0 terms.
