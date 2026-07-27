import math
import os
import copy
import numpy as np
from sklearn.cluster import DBSCAN

try:
    from ..utils import show_elapsed_time, bandpass_filter
except ImportError:
    from praasper.utils import show_elapsed_time, bandpass_filter

# plat = os.name.lower()
# check if ffmpeg exists in the system path or the pydub package can find it
# os.environ["PATH"] += os.pathsep + resource_path(f".\\ffmpeg\\{plat}")
# print(resource_path(f".\\ffmpeg\\{plat}"))


def _left_to_right_row_mean(rows):
    """Match Python sum(row)/len(row) via left-to-right float64 accumulation."""
    if rows.ndim != 2 or rows.shape[1] == 0:
        raise ValueError("rows must be a non-empty-width 2D array")
    return np.add.accumulate(rows, axis=1)[:, -1] / rows.shape[1]


def _iter_fine_scan_score_chunks(
    abs_diff, first_right, n_rights, win_size, ratio, chunk_size=4096,
):
    """Yield (base_offset, scores) for consecutive rights using batched sort.

    Scores are bit-identical to legacy:
      row = abs(arr[r-w:r] - arr[r-w-1:r-1]); sort; keep ratio; sum/len
    when abs_diff = abs(diff(arr)).
    """
    keep = int(win_size * ratio)
    first_diff = first_right - win_size - 1
    fast_ok = (
        n_rights > 0
        and win_size > 0
        and keep > 0
        and first_diff >= 0
        and first_diff + n_rights + win_size - 1 <= len(abs_diff)
    )
    if not fast_ok:
        raise ValueError("fine-scan span is out of bounds")

    base_off = 0
    while base_off < n_rights:
        take = min(chunk_size, n_rights - base_off)
        start = first_diff + base_off
        end = start + take + win_size - 1
        base = abs_diff[start:end]
        wins = np.lib.stride_tricks.sliding_window_view(base, win_size)
        block = np.array(wins, copy=True)
        block.sort(axis=1)
        scores = _left_to_right_row_mean(block[:, :keep])
        yield base_off, scores
        base_off += take


def autoPraditorWithTimeRange(params, audio_obj, which_set, stime=0, etime=-1, verbose=False, pre_filtered=None):
    params = copy.deepcopy(params)
    if etime == -1:
        ans_tps = autoPraditor(params, audio_obj, which_set, verbose=False, pre_filtered=pre_filtered)

    else:
        ans_tps = autoPraditor(params, audio_obj[stime*1000:etime*1000], which_set, verbose=False)
        ans_tps = [tp + stime for tp in ans_tps if 5 < tp <ans_tps[-1] - 5]
    
    ans_tps = sorted(ans_tps)
    return ans_tps




def autoPraditorBoth(params, audio_obj, verbose=False):
    """Run onset+offset; reuse one bandpass when cutoffs match."""
    params = copy.deepcopy(params)
    onset = params.get("onset", {})
    offset = params.get("offset", {})

    def _cut(d, key):
        v = d.get(key, 0)
        try:
            return float(eval(v) if isinstance(v, str) else v)
        except Exception:
            return float(v)

    c_on = (_cut(onset, "cutoff0"), _cut(onset, "cutoff1"))
    c_off = (_cut(offset, "cutoff0"), _cut(offset, "cutoff1"))

    if c_on == c_off:
        pre_filtered = bandpass_filter(
            np.array(audio_obj.get_array_of_samples()),
            lowcut=c_on[0],
            highcut=c_on[1],
            fs=audio_obj.frame_rate,
        )
        on = autoPraditorWithTimeRange(
            params, audio_obj, "onset", verbose=verbose, pre_filtered=pre_filtered,
        )
        off = autoPraditorWithTimeRange(
            params, audio_obj, "offset", verbose=verbose, pre_filtered=pre_filtered,
        )
    else:
        on = autoPraditorWithTimeRange(params, audio_obj, "onset", verbose=verbose)
        off = autoPraditorWithTimeRange(params, audio_obj, "offset", verbose=verbose)
    return on, off


def autoPraditor(params, audio_obj, which_set, verbose=False, pre_filtered=None):
    # 导入数据，并且遵循一定之格式
    for xset in params:
        for item in params[xset]:
            try:
                params[xset][item] = eval(params[xset][item])
            except:
                pass

    params = params[which_set]  # 选择是onset还是offset

    # 固定某些值
    params["ratio"] = 0.9
    params["win_size"] = int(50 / 44100 * audio_obj.frame_rate)
    params["ref_len"] = params["win_size"] * 5
    params["penalty"] = 10
    # params["numValid"] = 0.025 * audio_obj.frame_rate # 25 ms


    # print(params)
    _answer_frames = []

    _audio_obj = audio_obj

    _audio_samplerate = audio_obj.frame_rate

    if pre_filtered is not None:
        _audio_arr_filtered = pre_filtered.copy()
    else:
        _audio_arr_filtered = bandpass_filter(
            np.array(audio_obj.get_array_of_samples()),
            lowcut=params["cutoff0"],
            highcut=params["cutoff1"],
            fs=_audio_obj.frame_rate
        )

    # Audio已经准备好
    # 接下来就是第一步：DBSCAN聚类找噪声片段


    # 1.1. 降采样
    # 把一秒钟的音频分成n=40份

    _dsFactor = _audio_obj.frame_rate // 40
    # _audio_arr_ds = _audio_arr_filtered

    # 用取余容易得到[:-0]，返回一个空list
    # 用整除解决这个问题
    if len(_audio_arr_filtered) % _dsFactor != 0:
        _audio_arr_filtered = _audio_arr_filtered[:-(len(_audio_arr_filtered) % _dsFactor)]
    
    # warning or auto change?
    if which_set == "offset":
        _audio_arr_filtered = np.flip(_audio_arr_filtered)

    # Precompute adjacent abs-diff once for exact fine-scan batching.
    _abs_diff = np.abs(np.diff(_audio_arr_filtered))

    # max_frm_num = len(_audio_arr_filtered)
    _audio_arr_ds = _audio_arr_filtered.reshape((len(_audio_arr_filtered) // _dsFactor, _dsFactor))
    _audio_arr_ds = np.max(_audio_arr_ds, axis=1)  # 用max方法降采样

    # print(_audio_arr_ds[10:1000])

    _points_array = np.array([
        [_audio_arr_ds[i] for i in range(len(_audio_arr_ds) - 1)],
        [_audio_arr_ds[i + 1] for i in range(len(_audio_arr_ds) - 1)]
    ]).T




    # 音频太短，无法进行有效分析
    if len(_audio_arr_ds) < 2:
        return []

    _eps = params["eps_ratio"] * float(np.max(np.sort(_audio_arr_ds)[:int(.8 * len(_audio_arr_ds))]))  # 找到合适的radius，防止异常值


    # del _audio_arr_ds
    # gc.collect()

    _min_samples = math.ceil(0.3/_dsFactor * _audio_obj.frame_rate) #math.ceil(2 / (target_audio_samplerate/44100) / (interval*2/4281))
    try:
        _cluster = DBSCAN(eps=_eps, min_samples=_min_samples, metric="manhattan").fit(_points_array)
        # print(_cluster.labels_)

        # _cluster = DBSCAN_(eps=_eps, min_samples=_min_samples).fit(_points_array)
        # print(_cluster.labels_)
    except MemoryError:
        print("not enough memory")
        return []




    # To look for the label with which the coordinate is closet to the zero point
    # xy值加起来最小值 -> 最接近零点
    noise_label = 0
    for i in range(0, len(set(_cluster.labels_))-1):
        if np.min(np.sum(_points_array[_cluster.labels_ == i], axis=1)) < np.min(np.sum(_points_array[_cluster.labels_ == noise_label], axis=1)):
            noise_label = i
    _points_confirmed = _points_array[_cluster.labels_ == noise_label]
    # print(_labels, noise_label)

    # 把最小cluster以下的所有点都囊括进来
    _points_compensation = np.array(range(len(_points_array)))[np.sum(np.square(_points_array), axis=1) <= np.mean(np.sum(np.square(_points_confirmed), axis=1))]
    # print(_points_confirmed)

    _labels = _cluster.labels_

    for i in _points_compensation:
        _labels[int(i)] = noise_label

    _labels = [noise_label] * 3 + [i for i in _labels] + [noise_label] * 3  # 这句干啥用的？？？
    _indices_confirmed = [i-3 for i in range(len(_labels)) if _labels[i] == noise_label]  # or labels[i] == -1]

    # print(_indices_confirmed)


    # gather sampled area | target area

    _indices_completed = []
    for i in _indices_confirmed:
        for j in range(3):  # 原来是4，改成了3，只加上012
            if (i + j) not in _indices_completed:
                _indices_completed.append(i + j)

    # print(_indices_completed)

    _onsets = []
    _offsets = []
    for i in range(min(_indices_completed), max(_indices_completed) + 2):  # +2取不到 +1必定不存在
        if i in _indices_completed and (i - 1) not in _indices_completed:
            _onsets.append(i)
        elif i not in _indices_completed and (i - 1) in _indices_completed:
            _offsets.append(i - 1)

    # print(f" > Silence/Noise Onsets: {onsets}")  # 打印所有无声范围的onset
    # print(f" > Silence/Noise Offsets: {offsets}")  # 打印所有无声范围的offset

    # onset和offset的数量一定一样(? not really)
    # 把它俩成对组合后，筛除掉其中长度不够的（noise too short）


    while True:
        _bad_onoffsets = []
        for i in range(len(_offsets)-1):
            if (_onsets[i+1] - _offsets[i]) * _dsFactor /_audio_samplerate < .1:
                _bad_onoffsets.append(_onsets[i+1])
                _bad_onoffsets.append(_offsets[i])
        if len(_bad_onoffsets) == 0:
            break

        _onsets = [i for i in _onsets if i not in _bad_onoffsets]
        _offsets = [i for i in _offsets if i not in _bad_onoffsets]
    _onoffsets = [(_onsets[i], _offsets[i]) for i in range(len(_onsets))]

    # print(_onoffsets)

    # now offset means sound offset (not silence offset)
    # onset means sound onset (not silence onset)
    # with ProcessPoolExecutor(max_workers=threads) as executor:
    #     results = list(executor.map(process_items_with_params, *parameters, chunksize=threads))
    # print(np.cuda.get_device_id())
    # np.cuda.device = 1
    # print("---↘")
    total_num = len(_onoffsets)
    for i, (__offset, __onset) in enumerate(_onoffsets):
        if verbose:
            print(f"\r[{show_elapsed_time()}] ({os.path.basename(audio_obj.fpath)}) Drawing {which_set}(s) ({i+1}/{total_num}, {int((i+1)/total_num*100)}%)")

        # -------------------------------------------------
        # 强制跳过条件 Skip Condition

        if __onset <= 0 - 3:
            continue

        if __offset >= len(_cluster.labels_) + 3:
            continue

        # -----------------------------------------------

        __offset = 0 if __offset <= 0 else __offset
        # print(__offset * _dsFactor+1, __onset * _dsFactor, __offset * _dsFactor, __onset * _dsFactor-1)
        try:
            __candidate_y1_area = abs(np.array(
                _audio_arr_filtered[__offset * _dsFactor+1:__onset * _dsFactor] -
                _audio_arr_filtered[__offset * _dsFactor:__onset * _dsFactor-1]
            ))

        except ValueError:
            continue  # hit the bottom with no more frames

        __sample_startpoint = int(np.argmin(__candidate_y1_area) + __offset * _dsFactor)
        __sample_endpoint = __sample_startpoint - params["ref_len"]
        if __sample_endpoint < 0:
            __sample_endpoint = 0

        try:
            __candidate_y1_area = abs(np.array(
                _audio_arr_filtered[__sample_endpoint+1:__sample_startpoint] -
                _audio_arr_filtered[__sample_endpoint:__sample_startpoint - 1]
            ))
        except ValueError:
            __sample_startpoint = __sample_endpoint + params["ref_len"]
            __candidate_y1_area = abs(np.array(
                _audio_arr_filtered[__sample_endpoint+1:__sample_startpoint] -
                _audio_arr_filtered[__sample_endpoint:__sample_startpoint - 1]
            ))


        __candidate_y1_area = np.sort(__candidate_y1_area)[:int(len(__candidate_y1_area) * params["ratio"])]


        __y1_threshold = float(np.sum(__candidate_y1_area) / (__sample_startpoint - __sample_endpoint) * params["amp"])
        __ref_midpoint = int(__offset*_dsFactor + (__onset-__offset) * _dsFactor * 0.8)  # 3/4偏移量

        if i < len(_onoffsets) - 1:
            __ref_midpoint_next = int(_onoffsets[i+1][0]*_dsFactor + (_onoffsets[i+1][1]-_onoffsets[i+1][0]) * _dsFactor * 0.8)
        else:
            __ref_midpoint_next = len(_audio_arr_filtered)  # 设置为音频最后一帧的位置

        if i > 0:
            __ref_midpoint_prev = int(_onoffsets[i-1][0]*_dsFactor + (_onoffsets[i-1][1]-_onoffsets[i-1][0]) * _dsFactor * 0.8)
        else:
            __ref_midpoint_prev = 0  # 设置为音频第一帧的位置


        if __ref_midpoint < __sample_startpoint:
            __ref_midpoint = __sample_startpoint
        # print(np.argmin(candidate_y1_area), ref_midpoint)

        # ----------------- Processing onset area --------------

        # print(y1_threshold)

        __countValidPiece = 0
        __countBadPiece = 0
        __countDSTime = -1

        _final_answer = None
        __first_right = __ref_midpoint
        # Legacy loop starts countDSTime=-1, so when midpoint==next it still
        # enters once (right=midpoint). When midpoint>next it usually does not.
        if __ref_midpoint < __ref_midpoint_next:
            __n_rights = __ref_midpoint_next - __ref_midpoint
        elif __ref_midpoint == __ref_midpoint_next:
            __n_rights = 1
        else:
            __n_rights = 0
        __use_fast = False
        __chunk_iter = None
        if __n_rights > 0:
            try:
                __chunk_iter = _iter_fine_scan_score_chunks(
                    _abs_diff,
                    __first_right,
                    __n_rights,
                    params["win_size"],
                    params["ratio"],
                )
                __first_chunk = next(__chunk_iter)
                __use_fast = True
            except StopIteration:
                __use_fast = False
                __chunk_iter = None
                __first_chunk = None
            except ValueError:
                __use_fast = False
                __chunk_iter = None
                __first_chunk = None

        if __use_fast:
            def __all_chunks():
                yield __first_chunk
                yield from __chunk_iter

            __done = False
            for __base_off, __scores in __all_chunks():
                if __done:
                    break
                for __i, __y1_value in enumerate(__scores):
                    __countDSTime = __base_off + __i
                    if __y1_value > __y1_threshold:
                        __countValidPiece += 1
                    else:
                        __countBadPiece += 1  # params["penalty"]

                    if __countValidPiece - __countBadPiece * params["penalty"] <= 0:
                        __countValidPiece = 0
                        __countBadPiece = 0
                    elif __countValidPiece - __countBadPiece >= params["numValid"]:
                        _final_answer = __ref_midpoint + __countDSTime - __countValidPiece - __countBadPiece
                        if which_set == "offset":
                            _final_answer = len(_audio_arr_filtered) - (_final_answer + len(_audio_arr_filtered) % _dsFactor)
                        _answer_frames.append(_final_answer)
                        __done = True
                        break
        else:
            while __ref_midpoint + __countDSTime < __ref_midpoint_next:  # 遍历从midpoint到next midpoint之间的每一帧
                __countDSTime += 1

                __left_boundary = __ref_midpoint + __countDSTime - params["win_size"]
                __right_boundary = __ref_midpoint + __countDSTime

                try:
                    __raw_value = abs(_audio_arr_filtered[__left_boundary:__right_boundary] - _audio_arr_filtered[__left_boundary-1:__right_boundary-1])
                except ValueError:
                    break
                __raw_value.sort()
                __raw_value = __raw_value[:int(len(__raw_value) * params["ratio"])]

                __y1_value = sum(__raw_value)/len(__raw_value)

                if __y1_value > __y1_threshold:
                    __countValidPiece += 1
                else:
                    __countBadPiece += 1 #params["penalty"]

                if __countValidPiece - __countBadPiece * params["penalty"]  <= 0:
                    __countValidPiece = 0
                    __countBadPiece = 0

                elif __countValidPiece - __countBadPiece >= params["numValid"]:
                    _final_answer = __ref_midpoint + __countDSTime - __countValidPiece - __countBadPiece

                    if which_set == "offset":
                        _final_answer = len(_audio_arr_filtered) - (_final_answer +  len(_audio_arr_filtered) % _dsFactor)
                    _answer_frames.append(_final_answer)
                    break
        
        
        # if _final_answer is None:
            # continue

    # 对 _answer_frames 进行从小到大排序
    # print(_answer_frames)

    if which_set == "offset":
        _answer_frames.reverse()
    # print(_answer_frames)

    _answer_frames = list(set(_answer_frames))

    return [frm/_audio_samplerate for frm in _answer_frames]




