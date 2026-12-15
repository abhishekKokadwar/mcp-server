# Keyword routing comparison for PR #685

Local run with Python 3.12. Both runs use the same 12 follow-up queries, Trainer registry, platform-admin persona and empty policy. Each result must report keyword_fallback. Rank is the position of the expected tool among the first three results.

## Upstream main at 295bd7b

| Query | Expected tool | Rank | Returned tools (in order) |
| --- | --- | --- | --- |
| Can my cluster run a 70B model? | pre_flight | 2 | patch_runtime, pre_flight, run_custom_training |
| Do I have enough GPU memory to train mistral-7b? | estimate_resources | 2 | get_training_logs, estimate_resources, fine_tune |
| Which runtimes can I use for training? | list_runtimes | Miss | pre_flight, check_compatibility, estimate_resources |
| Get details of the torch-distributed runtime | get_runtime | Miss | get_training_logs, fine_tune, run_custom_training |
| Train my model from a custom container | run_container_training | 2 | fine_tune, run_container_training, run_custom_training |
| Print the training output for job abc | get_training_logs | Miss | fine_tune, patch_runtime, run_custom_training |
| What events happened for job abc? | get_training_events | 1 | get_training_events, fine_tune, wait_for_training |
| Wait for job abc to complete | wait_for_training | 1 | wait_for_training, fine_tune, get_training_events |
| Remove training job abc | delete_training_job | Miss | patch_runtime, fine_tune, list_training_jobs |
| Resume my suspended training job | update_training_job | 1 | update_training_job, fine_tune, list_training_jobs |
| Check the health of the server | health_check | 2 | get_training_logs, health_check, fine_tune |
| List the Trainer CRDs installed | inspect_crd | 1 | inspect_crd, check_compatibility, fine_tune |

Top-1: 4/12. Top-3: 8/12.

## PR #685 at 3ed3bdd

| Query | Expected tool | Rank | Returned tools (in order) |
| --- | --- | --- | --- |
| Can my cluster run a 70B model? | pre_flight | Miss | run_custom_training, run_container_training, fine_tune |
| Do I have enough GPU memory to train mistral-7b? | estimate_resources | 1 | estimate_resources, pre_flight, get_cluster_resources |
| Which runtimes can I use for training? | list_runtimes | 2 | get_training_logs, list_runtimes, get_runtime |
| Get details of the torch-distributed runtime | get_runtime | 1 | get_runtime, inspect_crd, get_cluster_resources |
| Train my model from a custom container | run_container_training | 1 | run_container_training, run_custom_training, fine_tune |
| Print the training output for job abc | get_training_logs | Miss | get_training_job, delete_training_job, update_training_job |
| What events happened for job abc? | get_training_events | 1 | get_training_events, inspect_controller, get_training_job |
| Wait for job abc to complete | wait_for_training | 1 | wait_for_training, get_training_job, delete_training_job |
| Remove training job abc | delete_training_job | 3 | patch_runtime, get_training_job, delete_training_job |
| Resume my suspended training job | update_training_job | 1 | update_training_job, get_training_job, delete_training_job |
| Check the health of the server | health_check | 1 | health_check, get_server_logs, check_compatibility |
| List the Trainer CRDs installed | inspect_crd | 1 | inspect_crd, check_compatibility, list_training_jobs |

Top-1: 8/12. Top-3: 10/12.

## Reproduce

On the PR checkout, run `uv run --locked --group dev python -m tests.eval.keyword_routing`. For the baseline, copy the same tests/eval/keyword_routing.py into a clean checkout of 295bd7b and run the identical command there.
