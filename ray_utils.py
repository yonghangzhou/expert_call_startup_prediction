# -*- coding:utf-8 -*- 

import os
import ray
from ray import tune, train
from ray.tune.schedulers import ASHAScheduler
from ray.tune import Checkpoint, CheckpointConfig
import traceback



def start_tune(config_fn, working_dir):
    storage_path, search_space, trainable_with_gpu, test_name, trial_times = config_fn()
    runtime_envs = {"working_dir": working_dir}
    checkpoint_path = os.path.join(storage_path, test_name)
    results = None

    try:
        ray.init(address="auto", ignore_reinit_error=True, runtime_env=runtime_envs)
        if tune.Tuner.can_restore(checkpoint_path):
            print("中断恢复>>>>")
            tuner = tune.Tuner.restore(os.path.join(storage_path, test_name), trainable=trainable_with_gpu, restart_errored=True)

        else:

            tuner = tune.Tuner(
                trainable_with_gpu,
                run_config=train.RunConfig(
                    checkpoint_config=CheckpointConfig(num_to_keep=1),
                    storage_path=storage_path,
                    name=test_name,
                    failure_config=train.FailureConfig(max_failures=3),
                ),

                tune_config=tune.TuneConfig(
                    num_samples=trial_times,
                    scheduler=ASHAScheduler(metric="test_f1", mode="max", grace_period=30),
                ),

                param_space=search_space,
            )
        results = tuner.fit()

    except Exception as e:

        traceback.print_exc()

    return results
