"""
@Fire
https://github.com/fire717

Typical usage (@mc-cat-tty):
    time CUDA_DEVICE_ORDER=PCI_BUS_ID python -m train \
        --GPU_ID 1 --dataset h36m --save_dir ../results/h36m_SCARF/bs_6_a_4_gk_5x5/try1 --label mpii_pretrained_h36m_finetuned_scarf_finetuned \
        --learning_rate 1e-4 --weight_decay 1e-4 --optimizer Adam --epochs 30 --scheduler MultiStepLR-15,25-0.1 \
        --default_ckpt checkpoints/mpii_pretrained_h36m_finetuned/mpii_pretrained_h36m_finetuned.pth \
        --img_path ../datasets/h36m_SCARF/all_scarf_b6_6_a_4_gk_5x5/h36m_SCARF \
        --train_label_path ../datasets/h36m_SCARF/all_scarf_b6_6_a_4_gk_5x5/h36m_anno/train.json \
        --val_label_path ../datasets/h36m_SCARF/all_scarf_b6_6_a_4_gk_5x5/h36m_anno/val.json
"""
from lib import init, Data, MoveNet, Task
from config import cfg
from lib.utils.utils import arg_parser, update_tuner_cfg
import os, json


def main(cfg):
    init(cfg)

    # check if the configuration information is already available in the logs, and update it.
    label_config = f'{os.path.join(cfg["save_dir"], cfg["label"])}/cfg.txt'
    if os.path.exists(label_config):
        with open(label_config, 'r') as file:
            cfg_temp = json.load(file)
        update_tuner_cfg(cfg,cfg_temp)
    cfg["ckpt"] = f'{cfg["save_dir"]}/{cfg["label"]}/newest.json'
    
    # Setup model
    model = MoveNet(num_classes=cfg["num_classes"],
                    width_mult=cfg["width_mult"],
                    mode='train')
    
    # Setup data
    data = Data(cfg)
    train_loader, val_loader = data.getTrainValDataloader()

    # Setup network
    run_task = Task(cfg, model)
    run_task.modelLoad(model_path=cfg["ckpt"])
    with open(f'{os.path.join(cfg["save_dir"], cfg["label"])}/cfg.txt', 'w') as convert_file:
        convert_file.write(json.dumps(cfg))
    
    # Run the training
    run_task.train(train_loader, val_loader)


if __name__ == '__main__':
    cfg = arg_parser(cfg)
    main(cfg)
