def load_crop_health_model(model_path):
    # Define the model architecture (must match the original architecture used for training)
    model = Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),  # conv1
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # conv2
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(64 * 64 * 64, 128),  # fc1
        nn.ReLU(),
        nn.Linear(128, 3)  # fc2
    )
    
    # Load the state dict with strict=False to handle naming mismatches
    state_dict = torch.load(model_path)
    
    # Create a mapping from old names to new names
    name_mapping = {
        'conv1.weight': '0.weight',
        'conv1.bias': '0.bias',
        'conv2.weight': '3.weight',
        'conv2.bias': '3.bias',
        'fc1.weight': '7.weight',
        'fc1.bias': '7.bias',
        'fc2.weight': '9.weight',
        'fc2.bias': '9.bias'
    }
    
    # Rename the state dict keys
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = name_mapping.get(key, key)
        new_state_dict[new_key] = value
    
    # Load the modified state dict
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    
    return model 