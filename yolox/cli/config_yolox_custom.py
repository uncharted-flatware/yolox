"""
Custom YOLOX Config settings
"""

from yolox.config import YoloxConfig


def get_yolox_config_ocsort(yolox_size: str, model_name: str) -> YoloxConfig:
    """
    get custom config params based on yolox model size
    (adapted from Fast-Deep-OC-Sort code)

    yolox_size: YOLOX model size specified in weights_path; `small`, `tiny` or `large`
    model_name: model name
    """
    num_classes = 1
    if yolox_size == "tiny":
        depth = 0.33
        width = 0.375
        input_size = (416, 416)
        test_size = (416, 416)
        mosaic_scale = (0.5, 1.5)
        random_size = (10, 20)
    elif yolox_size == "small":
        depth = 0.33
        width = 0.50
        input_size = (640, 640)
        test_size = (640, 640)
        mosaic_scale = (0.5, 1.5)
        random_size = (10, 20)
    elif yolox_size == "large":
        depth = 1.33
        width = 1.25
        mosaic_scale = (0.1, 2.0)
        random_size = (18, 32)
        input_size = (800, 1440)
        test_size = (800, 1440)

    yconfig = YoloxConfig(
        name=model_name,
        num_classes=num_classes,
        depth=depth,
        width=width,
        input_size=input_size,
        test_size=test_size,
        mosaic_scale=mosaic_scale,
        random_size=random_size,
        enable_mixup=False,
        max_epoch=80,
        print_interval=20,
        eval_interval=5,
        test_conf=0.1,
        nmsthre=0.7,
        no_aug_epochs=10,
        basic_lr_per_img=0.001 / 64.0,
        warmup_epochs=1,
    )

    return yconfig
