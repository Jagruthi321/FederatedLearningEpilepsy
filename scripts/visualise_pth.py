import torch

model_path = "saved_models/chb05_local.pth"

# Load full model (if saved with torch.save(model))
model = torch.load(model_path)

print(model)
state_dict = torch.load("saved_models/chb05_local.pth")

print(state_dict.keys())   # see layers