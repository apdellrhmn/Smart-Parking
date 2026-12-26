from train_small import small_input,torch,build_model,CLASSES
from pathlib import Path
from functools import lru_cache
@lru_cache(1)
def load():
    m=build_model('cnn',False)
    m.load_state_dict(torch.load(Path(__file__).with_name('cnn32.pt'),map_location='cpu',weights_only=True))
    return m.eval()
@torch.inference_mode()
def predict(im):
    return CLASSES[load()(torch.from_numpy(small_input(im)).permute(2,0,1)[None]).argmax().item()]
