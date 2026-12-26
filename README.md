# Heat Attention

## Getting started
Create a python 3.13 environment and install the modules.
```bash
conda create -y -n heatattention python=3.13
conda activate heatattention
pip install -r requirements.txt
```

## Hyperpartisan
Preprocess the data before training.
```bash
python hp_preprocess.py
python classification.py --input_dir data/hyperpartisan --save_dir results/hyperpartisan
```

## Imdb
Run the following training command.
```bash
python classification.py --input_dir data/imdb --save_dir results/imdb
```

## Wikihop
Download the dataset from [qangaroo](http://qangaroo.cs.ucl.ac.uk/), unzip the file and put **train.json** and **dev.json** of folder **wikihop** inside **data/wikihop**. Tokenize the data before training.
```bash
python wikihop.py --data-dir data/wikihop --save-dir results/wikihop --prepare-data
python wikihop.py --data-dir data/wikihop --save-dir results/wikihop
```
