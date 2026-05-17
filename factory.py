from unet import UNet

def get_model(model_name, in_channels, num_classes):
    if model_name.lower() == 'unet':
        return UNet(in_channels=in_channels, num_classes=num_classes)
    else:
        raise ValueError(f"Model {model_name} is not supported.")