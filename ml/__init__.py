"""A machine-learning gesture classifier trained on recorded landmarks.

    data.py      load the training CSVs (data/train/) into numpy arrays
    augment.py   mirrored and rotated copies of the training frames
    features.py  21 landmarks -> 63 position- and size-independent numbers
    train.py     leave-one-session-out validation, final fit, save model
    evaluate.py  score the saved model on the validation clips (data/val/)
    predict.py   use the saved model: landmarks -> label
"""
