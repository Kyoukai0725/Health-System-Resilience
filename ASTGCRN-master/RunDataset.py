import os
import sys

file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(file_dir)

import torch
import numpy as np
import torch.nn as nn
import argparse
import configparser

from models.ASTGCRN import ASTGCRN as Network
from BasicTrainer import Trainer
from lib.TrainInits import init_seed, print_model_parameters
from lib.dataloader import get_dataloader
from lib.logger import get_logger
from lib.metrics import masked_mae


def build_args(dataset: str, model: str = "ASTGCRN") -> argparse.Namespace:
    config_file = f"config/{dataset}_{model}.conf"
    config = configparser.ConfigParser()
    if not os.path.exists(config_file):
        raise SystemExit(f"config not found: {config_file}")
    config.read(config_file)

    p = argparse.ArgumentParser(description="ASTGCRN runner with --dataset")
    p.add_argument("--dataset", default=dataset, type=str)
    p.add_argument("--mode", default="train", type=str)
    p.add_argument("--debug", default=False, type=bool)
    p.add_argument("--model", default=model, type=str)
    p.add_argument("--cudaid", default=0, type=int)

    # data
    p.add_argument("--val_ratio", default=config["data"]["val_ratio"], type=float)
    p.add_argument("--test_ratio", default=config["data"]["test_ratio"], type=float)
    p.add_argument("--lag", default=config["data"]["lag"], type=int)
    p.add_argument("--horizon", default=config["data"]["horizon"], type=int)
    p.add_argument("--num_nodes", default=config["data"]["num_nodes"], type=int)
    p.add_argument("--tod", default=config["data"]["tod"], type=eval)
    p.add_argument("--normalizer", default=config["data"]["normalizer"], type=str)
    p.add_argument("--column_wise", default=config["data"]["column_wise"], type=eval)
    p.add_argument("--default_graph", default=config["data"]["default_graph"], type=eval)
    p.add_argument("--distance_file", default=config["data"]["distance_file"], type=str)
    p.add_argument("--id_filename", default=config["data"]["id_filename"], type=str)
    p.add_argument("--type", default=config["data"]["type"], type=str)

    # model
    p.add_argument("--input_dim", default=config["model"]["input_dim"], type=int)
    p.add_argument("--output_dim", default=config["model"]["output_dim"], type=int)
    p.add_argument("--embed_dim", default=config["model"]["embed_dim"], type=int)
    p.add_argument("--rnn_units", default=config["model"]["rnn_units"], type=int)
    p.add_argument("--num_layers", default=config["model"]["num_layers"], type=int)
    p.add_argument("--cheb_k", default=config["model"]["cheb_order"], type=int)

    # train
    p.add_argument("--loss_func", default=config["train"]["loss_func"], type=str)
    p.add_argument("--seed", default=config["train"]["seed"], type=int)
    p.add_argument("--batch_size", default=config["train"]["batch_size"], type=int)
    p.add_argument("--epochs", default=config["train"]["epochs"], type=int)
    p.add_argument("--lr_init", default=config["train"]["lr_init"], type=float)
    p.add_argument("--weight_decay", default=config["train"]["weight_decay"], type=float)
    p.add_argument("--lr_decay", default=config["train"]["lr_decay"], type=eval)
    p.add_argument("--lr_decay_rate", default=config["train"]["lr_decay_rate"], type=float)
    p.add_argument("--lr_decay_step", default=config["train"]["lr_decay_step"], type=str)
    p.add_argument("--early_stop", default=config["train"]["early_stop"], type=eval)
    p.add_argument("--early_stop_patience", default=config["train"]["early_stop_patience"], type=int)
    p.add_argument("--grad_norm", default=config["train"]["grad_norm"], type=eval)
    p.add_argument("--max_grad_norm", default=config["train"]["max_grad_norm"], type=int)
    p.add_argument("--teacher_forcing", default=False, type=bool)
    p.add_argument("--real_value", default=config["train"]["real_value"], type=eval)
    p.add_argument("--exp_id", default=config["train"]["exp_id"], type=int)
    p.add_argument("--runs", default=1, type=int)

    # test
    p.add_argument("--mae_thresh", default=config["test"]["mae_thresh"], type=eval)
    p.add_argument("--mape_thresh", default=config["test"]["mape_thresh"], type=float)

    # log
    p.add_argument("--log_dir", default="./log", type=str)
    p.add_argument("--log_step", default=config["log"]["log_step"], type=int)
    p.add_argument("--plot", default=config["log"]["plot"], type=eval)
    p.add_argument("--disc", default="Info", type=str)

    args = p.parse_args()
    return args


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, type=str, help="e.g. PHARM30_PRE / PHARM30_POST / PHARM")
    p.add_argument("--mode", default="train", type=str)
    p.add_argument("--cudaid", default=0, type=int)
    cli, _ = p.parse_known_args()

    args = build_args(cli.dataset)
    args.mode = cli.mode
    args.cudaid = cli.cudaid

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cudaid)
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_seed(args.seed)
    args.log_dir = os.path.join("./log", args.dataset, args.model)
    args.model_dir = os.path.join("./pre-trained", args.dataset, args.model)
    os.makedirs(args.model_dir, exist_ok=True)

    logger = get_logger(args)
    logger.info(str(args)[10:-1])

    train_loader, val_loader, test_loader, scaler = get_dataloader(args, normalizer=args.normalizer)
    model = Network(args).to(args.device)
    for p_ in model.parameters():
        if p_.dim() > 1:
            nn.init.xavier_uniform_(p_)
    print_model_parameters(model, logger)

    loss = masked_mae
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_init, weight_decay=args.weight_decay)

    trainer = Trainer(model, loss, optimizer, train_loader, val_loader, test_loader, scaler, args, logger, run=0)
    trainer.train()


if __name__ == "__main__":
    main()

