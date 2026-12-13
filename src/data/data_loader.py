"""Public loading interface backed exclusively by versioned manifests."""
from data.manifests import load_data
def load_chest_xray(data_dir=None,img_size=(224,224),merge_val_into_train=True): return load_data('pneumonia')
def load_oct(data_dir=None,img_size=(224,224)): return load_data('oct')
def load_ham10000(data_dir=None,img_size=(224,224)): return load_data('skin')
def load_brain_mri(data_dir=None,img_size=(256,256)): return load_data('brain')
