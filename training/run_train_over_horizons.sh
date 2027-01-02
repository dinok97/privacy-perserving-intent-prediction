#!/bin/bash

# h is horizon (time to event)
for h in 0.5 1.0 1.5 2.0 2.5; do
    # run training and save the models under 'runs' directory
    python train_intent.py --horizon $h --output runs/h$h --data "../data/pipeline_results/data"
done

# test the trained models and save the result under 'results' directory
python test_horizons.py --runs runs --output-dir results --data "../data/pipeline_results/data"