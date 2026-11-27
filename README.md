# Titanic survival classifier

A decision tree predicts passenger survival from class, recorded sex, age and fare. The project uses a stratified 80/20 split and a majority-class baseline.

## Results and limitations

The depth-4 tree correctly classified 114 of 143 test passengers (79.7%). Always predicting the training set's majority outcome (died) gave 59.4% accuracy. The tree improved accuracy by 20.3 percentage points. Its binary prediction MSE was 0.203.

Among passengers who died, 72 were correctly classified and 13 were predicted to survive. Among survivors, 42 were correctly classified and 16 were predicted to die.

Recorded sex had the highest feature importance (54.5%). Increasing maximum depth from 4 to 12 changed training accuracy from 84.8% to 96.8%, while test accuracy went from 79.7% to 77.6%. Extra splits can fit details peculiar to the training passengers.

Dropping incomplete records excluded 177 passengers with missing age. Results depend on one small test split and may differ for passengers whose ages were never recorded.

![Tree depth comparison](charts/tree_depth.png)

## Run the project

From the extracted project folder, run:

    python -m pip install -r requirements.txt
    python train.py
    jupyter notebook titanic_classifier.ipynb

The notebook includes the confusion matrix, depth sweep and feature rankings. The bundled CSV contains selected columns from [Seaborn Titanic](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv).
