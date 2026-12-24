"""Use the native RGB for each current view, both offline and online."""
from PIL import Image
from posttrain.adapters.bench2dex.settings import IMAGE
def picture(im):
    return im.convert("RGB").resize((IMAGE,IMAGE), Image.Resampling.BICUBIC)
