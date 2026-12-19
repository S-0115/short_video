# plot_data 说明

本目录存放 `plot/` 下画图代码所用的数据文件，按画图代码分别存放在同名子目录中。

## 数据文件与原位置对照

| 画图代码 | 本目录中的文件 | 原位置（相对仓库根目录） |
|---|---|---|
| `plot/plot_decision_process.py` | `plot_decision_process/sampled_traces_for_test_35` | `algorithms/pdas/logs/dataset/user_0/sampled_traces_for_test_35` |
| `plot/plot_decision_process.py` | `plot_decision_process/35` | `algorithms/data/network_traces/sampled_traces_for_test/35` |
| `plot/plot_network_cluster.py` | `plot_network_cluster/trace_5_` | `algorithms/secbad/logs/secbad_test/logs_short_video_env/dataset/user_0/trace_5_` |
| `plot/plot_network_cluster.py` | `plot_network_cluster/trace_9_` | `algorithms/secbad/logs/secbad_test/logs_short_video_env/dataset/user_0/trace_9_` |
| `plot/plot_network_cluster.py` | `plot_network_cluster/trace_2_` | `algorithms/secbad/logs/secbad_test/logs_short_video_env/dataset/user_0/trace_2_` |
| `plot/plot_view_type_cluster.py` | `plot_view_type_cluster/trace_0_` | `algorithms/secbad/logs/data_for_exp3_2/trace_0_` |
| `plot/plot_segment_structure_network.py` | `plot_segment_structure_network/17` | `algorithms/data/network_traces/sampled_traces_for_test/17` |
| `plot/plot_segment_structure_network.py` | `plot_segment_structure_network/24` | `algorithms/data/network_traces/sampled_traces_for_test/24` |
| `plot/plot_mesurement_study.ipynb` | `plot_mesurement_study/play_time_in_s` | `algorithms/play_time_in_s` |
| `plot/plot_mesurement_study.ipynb` | `plot_mesurement_study/play_percentage` | `algorithms/play_percentage` |

## 无外部数据的画图代码

- `plot/plot_experient_result.ipynb`：数据内嵌在 Notebook 中，不需要外部数据文件。

## 保留在原位置的大文件

以下文件较大，未移动到本目录；Notebook 中仍使用其原路径：

| 原位置（相对仓库根目录） | 说明 |
|---|---|
| `algorithms/data/network_traces/NewFile-HighDensity-4G.txt` | `plot/plot_mesurement_study.ipynb` 使用；本地已提供，约 77MB，不提交到 GitHub |

## 尚未包含的数据文件

`plot/plot_mesurement_study.ipynb` 还依赖以下文件，当前仓库中不存在；Notebook 中仍保留其原路径：

| 期望路径（相对仓库根目录） | 说明 |
|---|---|
| `algorithms/data/playback.txt` | 未包含在仓库中 |
| `algorithms/data/download.txt` | 未包含在仓库中 |

`play_time_in_s` 和 `play_percentage` 为测量研究使用的数据文件，用于 `plot/plot_mesurement_study.ipynb`。
