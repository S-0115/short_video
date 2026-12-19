import math
import os
import sys

PLOT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(PLOT_DIR)
sys.path.insert(0, BASE_DIR)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.core.pylabtools import figsize

from algorithms.PBR_ARD.config_algorithm import alpha

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams.update({
    "font.size": 30,          # 默认文字
    "axes.titlesize": 30,     # 标题
    "axes.labelsize": 30,     # 坐标轴标签
    "xtick.labelsize": 30,    # x 轴刻度
    "ytick.labelsize": 30,    # y 轴刻度
    "legend.fontsize": 30,    # 图例
})

def load_trace(file_path):
    BW_ADJUST_PARA = 1
    cooked_time = []
    cooked_bw = []
    with open(file_path, 'rb') as f:
        for line in f:
            parse = line.split()
            cooked_time.append(float(parse[0]))
            cooked_bw.append(float(parse[1])*BW_ADJUST_PARA)

    return cooked_time, cooked_bw

# trace_id = 31
# trace_file = 'network_traces/sampled_traces_for_test/' + str(trace_id)
#
# bw_time, bw = load_trace(trace_file)
#
# t_len = 400
# for i in range(10):
#     t_start = i * t_len
#     fig, ax = plt.subplots(figsize=(12,4), facecolor='white')
#     ax.set_facecolor('#f5f5f5')
#
#     ax.set_xticks(np.arange(0, t_len + 9, 50))
#     ax.set_xlim(0, 400)
#
#     y_max = max(bw[t_start: t_start+t_len])
#     ax.set_yticks(np.arange(0, 50 + 4.9, 10))
#     ax.set_ylim(0, 50)
#     for y in np.arange(0, 50 + 4.9, 10):
#         ax.axhline(y=y, color='grey', linestyle='-', linewidth=1.5, alpha=0.5)
#
#     ax.set_xlabel('Time (s)')
#     ax.set_ylabel('Throughput (Mbps)')
#     ax.plot(np.arange(t_len), bw[t_start: t_start+t_len], linewidth=1.5, color=(80 / 255, 167 / 255, 252 / 255))
#
#     # plt.savefig('./throughput_time.svg')
#     plt.tight_layout(
#         pad=1.6,  # 整体边距
#         w_pad=0.5,  # 横向子图间距
#         h_pad=0.1  # 纵向子图间距
#     )
#     plt.show()

# trace_id2figs = {
#     1:[6,7],
#     2:[7],
#     8:[3],
#     9:[0],
#     12:[3,5],
#     16:[2,],
#     17:[1,7],
#     24:[1,8],
# }
#
# for trace_id in trace_id2figs:
#     print(trace_id)
#     trace_file = 'network_traces/sampled_traces_for_test/' + str(trace_id)
#
#     bw_time, bw = load_trace(trace_file)
#     t_len = 400
#     for i in trace_id2figs[trace_id]:
#         t_start = i * t_len
#         fig, ax = plt.subplots(figsize=(12,4), facecolor='white')
#         ax.set_facecolor('#f5f5f5')
#
#         ax.set_xticks(np.arange(0, t_len + 9, 50))
#         ax.set_xlim(0, 400)
#
#         y_max = max(bw[t_start: t_start+t_len])
#         ax.set_yticks(np.arange(0, 50 + 4.9, 10))
#         ax.set_ylim(0, 50)
#         for y in np.arange(0, 50 + 4.9, 10):
#             ax.axhline(y=y, color='grey', linestyle='-', linewidth=1.5, alpha=0.5)
#
#         ax.set_xlabel('Time (s)')
#         ax.set_ylabel('Throughput (Mbps)')
#         ax.plot(np.arange(t_len), bw[t_start: t_start+t_len], linewidth=1.5, color=(80 / 255, 167 / 255, 252 / 255))
#
#         # plt.savefig('./throughput_time.svg')
#         plt.tight_layout(
#             pad=1.6,  # 整体边距
#             w_pad=0.5,  # 横向子图间距
#             h_pad=0.1  # 纵向子图间距
#         )
#         plt.show()

trace_id2figs = {
    17:[7],
    24:[1,8],
}

fig = plt.figure(figsize=(18,4), facecolor='white')

subplot_num = 0
y_lim_axs = [40, 50, 50]
axvline_axs = [
    # [38,55,77,108,215,230,252,288,307,325,345],
    [71,109,214,250,288,307,325,345],
    [98,120,210,307,330,368,383],
    [63,99,126,161,203,240,254,322]
]
for trace_id in trace_id2figs:
    trace_file = os.path.join(PLOT_DIR, 'plot_data', 'plot_segment_structure_network', str(trace_id))
    bw_time, bw = load_trace(trace_file)

    t_len = 400
    for i in trace_id2figs[trace_id]:
        t_start = i * t_len
        ax = fig.add_subplot(1,3,subplot_num + 1)
        ax.set_facecolor('#f5f5f5')

        ax.set_xticks(np.arange(0, t_len + 49, 100))
        ax.set_xlim(0, 400)
        ax.set_yticks(np.arange(0, 51, 25))
        ax.set_ylim(0, 50)
        for y in np.arange(0, 51, 10):
            ax.axhline(y=y, color='grey', linestyle='-', linewidth=1.5, alpha=0.5)

        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('吞吐量 (Mbps)')
        ax.plot(np.arange(t_len), bw[t_start: t_start+t_len], linewidth=2, color=(80 / 255, 167 / 255, 252 / 255))

        axvlines = axvline_axs[subplot_num]
        for x in axvlines:
            ax.axvline(x, color='k', linestyle='--', linewidth=2, alpha=0.8)
        # ax.axvline(x=24, color='k', linestyle='--', linewidth=1.5)
        # ax.axvline(x=55, color='k', linestyle='--', linewidth=1.5)
        # ax.axvline(x=82, color='k', linestyle='--', linewidth=1.5)
        # ax.axvline(x=89.5, color='k', linestyle='--', linewidth=1.5)
        # ax.axvline(x=108, color='k', linestyle='--', linewidth=1.5)

        subplot_num += 1


plt.tight_layout(
    pad=0.1,  # 整体边距
    w_pad=0.1,  # 横向子图间距
    h_pad=0  # 纵向子图间距
)
# fig.text(
#     0.5, 0,                      # (x, y) in figure coordinates
#     '(a) Segmented structure of throughput',
#     ha='center',
#     va='bottom',
#     fontsize=20
# )
plt.savefig('./plot_segment_structure_network.svg')
plt.show()

