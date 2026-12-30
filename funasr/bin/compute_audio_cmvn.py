import os
import json
import math
from itertools import islice
import numpy as np
import torch
import hydra
import logging
from omegaconf import DictConfig, OmegaConf

from funasr.register import tables
from funasr.download.download_model_from_hub import download_model
from funasr.train_utils.set_all_random_seed import set_all_random_seed


@hydra.main(config_name=None, version_base=None)
def main_hydra(kwargs: DictConfig):
    """Main hydra.
    
        Args:
            kwargs: Additional keyword arguments.
        """
    if kwargs.get("debug", False):
        import pdb

        pdb.set_trace()

    assert "model" in kwargs
    if "model_conf" not in kwargs:
        logging.info("download models from model hub: {}".format(kwargs.get("hub", "ms")))
        kwargs = download_model(is_training=kwargs.get("is_training", True), **kwargs)

    main(**kwargs)


def main(**kwargs):
    """Compute feature normalization statistics over the selected audio batches.

    A scale between zero and one selects that fraction of batches, rounded
    down with a minimum of one for a nonempty loader. Negative scales and
    scales of one or more consume the full input. Zero and non-finite scales
    are invalid.
    """
    scale = kwargs.get("scale", -1.0)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    if scale == 0:
        raise ValueError("scale=0 selects no batches; use a positive fraction or -1 for all batches")
    print(kwargs)
    # set random seed
    # tables.print()
    set_all_random_seed(kwargs.get("seed", 0))
    torch.backends.cudnn.enabled = kwargs.get("cudnn_enabled", torch.backends.cudnn.enabled)
    torch.backends.cudnn.benchmark = kwargs.get("cudnn_benchmark", torch.backends.cudnn.benchmark)
    torch.backends.cudnn.deterministic = kwargs.get("cudnn_deterministic", True)

    tokenizer = kwargs.get("tokenizer", None)

    # build frontend if frontend is none None
    frontend = kwargs.get("frontend", None)
    if frontend is not None:
        frontend_class = tables.frontend_classes.get(frontend)
        frontend = frontend_class(**kwargs["frontend_conf"])
        kwargs["frontend"] = frontend
        kwargs["input_size"] = frontend.output_size()

    # dataset
    dataset_class = tables.dataset_classes.get(kwargs.get("dataset", "AudioDataset"))
    dataset_train = dataset_class(
        kwargs.get("train_data_set_list"),
        frontend=frontend,
        tokenizer=None,
        is_training=False,
        **kwargs.get("dataset_conf"),
    )

    # dataloader
    batch_sampler = kwargs["dataset_conf"].get("batch_sampler", "BatchSampler")
    batch_sampler_class = tables.batch_sampler_classes.get(batch_sampler)
    dataset_conf = kwargs.get("dataset_conf")
    dataset_conf["batch_type"] = "example"
    dataset_conf["batch_size"] = 1
    dataset_conf["num_workers"] = os.cpu_count() or 32
    batch_sampler_train = batch_sampler_class(dataset_train, is_training=False, **dataset_conf)

    dataloader_train = torch.utils.data.DataLoader(
        dataset_train, collate_fn=dataset_train.collator, **batch_sampler_train
    )

    num_batches = len(dataloader_train)
    # A positive fraction of a nonempty dataset should select at least one batch.
    limit = min(num_batches, max(1, int(scale * num_batches))) if 0 < scale < 1 else None
    expected_batches = num_batches if limit is None else limit
    log_step = max(1, expected_batches // 100)

    total_frames = 0
    for batch_idx, batch in enumerate(islice(dataloader_train, limit), start=1):
        if batch_idx % log_step == 0 or batch_idx == expected_batches:
            logging.info("Processing batch %d/%d", batch_idx, expected_batches)

        fbank = batch["speech"].numpy()[0, :, :].astype(np.float64, copy=False)
        frames = len(fbank)
        if not frames:
            continue
        if not np.isfinite(fbank).all():
            raise ValueError(f"Non-finite CMVN features in batch {batch_idx}")

        # Keep the raw sums for cmvn.json. For am.mvn, merge centered
        # sums of squares to avoid subtracting almost equal large numbers.
        batch_sum = fbank.sum(axis=0)
        batch_squares = np.square(fbank).sum(axis=0)
        batch_mean = batch_sum / frames
        batch_m2 = np.square(fbank - batch_mean).sum(axis=0)
        if total_frames == 0:
            mean_stats = batch_sum
            var_stats = batch_squares
            m2 = batch_m2
        else:
            delta = batch_mean - mean_stats / total_frames
            m2 += batch_m2 + np.square(delta) * (total_frames * frames / (total_frames + frames))
            mean_stats += batch_sum
            var_stats += batch_squares
        total_frames += frames

    if total_frames == 0:
        raise ValueError("Cannot compute CMVN: no feature frames in the selected batches")

    cmvn_info = {
        "mean_stats": mean_stats.tolist(),
        "var_stats": var_stats.tolist(),
        "total_frames": total_frames,
    }
    cmvn_file = kwargs.get("cmvn_file", "cmvn.json")
    # import pdb;pdb.set_trace()
    with open(cmvn_file, "w") as fout:
        fout.write(json.dumps(cmvn_info))

    mean = -1.0 * mean_stats / total_frames
    # Match GlobalMVN's variance floor. A constant column should map to
    # zero after centering, even when this run contains only one frame.
    var = 1.0 / np.sqrt(np.maximum(m2 / total_frames, 1.0e-20))
    dims = mean.shape[0]
    am_mvn = os.path.join(os.path.dirname(cmvn_file), "am.mvn")
    with open(am_mvn, "w") as fout:
        fout.write(
            "<Nnet>"
            + "\n"
            + "<Splice> "
            + str(dims)
            + " "
            + str(dims)
            + "\n"
            + "[ 0 ]"
            + "\n"
            + "<AddShift> "
            + str(dims)
            + " "
            + str(dims)
            + "\n"
        )
        fout.write("<LearnRateCoef> 0 [ " + " ".join([str(item) for item in mean]) + " ]\n")
        fout.write("<Rescale> " + str(dims) + " " + str(dims) + "\n")
        fout.write("<LearnRateCoef> 0 [ " + " ".join([str(item) for item in var]) + " ]\n")
        fout.write("</Nnet>" + "\n")


"""
python funasr/bin/compute_audio_cmvn.py \
--config-path "/Users/zhifu/funasr1.0/examples/aishell/paraformer/conf" \
--config-name "train_asr_paraformer_conformer_12e_6d_2048_256.yaml" \
++train_data_set_list="/Users/zhifu/funasr1.0/data/list/audio_datasets.jsonl" \
++cmvn_file="/Users/zhifu/funasr1.0/data/list/cmvn.json" \
++dataset_conf.num_workers=0
"""
if __name__ == "__main__":
    main_hydra()
