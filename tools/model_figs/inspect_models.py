import os, json
os.environ["TF_USE_LEGACY_KERAS"]="1"; os.environ["CUDA_VISIBLE_DEVICES"]=""
import tensorflow as tf
from tf_keras.models import Model
from tf_keras.layers import Input, GlobalAveragePooling1D, SpatialDropout1D, Rescaling
from akida_models.layer_blocks import kernelized_block
from akida_models.tenn_recurrent.convert_recurrent import convert_to_stateful
import akida_models

def build(name, input_shape, channels, sub, ncls):
    i = Input(shape=input_shape, dtype=tf.int16, name="input")
    x = Rescaling(1./2**15, 0, name="rescaling")(i)
    for k,(c,s) in enumerate(zip(channels, sub)):
        x = kernelized_block(x, 32, c, subsampling=s, add_batchnorm=True, relu_activation='ReLU', name=f'ssm_layer_{k}')
        x = SpatialDropout1D(0.1)(x)
    x = kernelized_block(x, 32, ncls, subsampling=False, add_batchnorm=False, relu_activation=False, name='ssm_layer_head')
    x = GlobalAveragePooling1D(name='gap')(x)
    return Model(i, x, name=name)

out = {}
cfgs = {
 "sc12": ((16384,1), [8,16,32,64,96,128], [4,4,2,2,2,2], 12),
 "uored": ((8192,1), [8,16,32,64], [4,4,4,4], 4),
}
# sanity: library SC12 identical to local build
lib = akida_models.tenn_recurrent_sc12()
print("lib sc12 params", lib.count_params())
for k,(shape,ch,sub,n) in cfgs.items():
    m = build("m_"+k, shape, ch, sub, n)
    kern = []
    for l in m.layers:
        kern.append((l.name, type(l).__name__, str(l.output_shape), l.count_params()))
    s = convert_to_stateful(m, 256)
    st = []
    for l in s.layers:
        st.append((l.name, type(l).__name__, str(l.output_shape), l.count_params(), [tuple(w.shape) for w in l.weights]))
    out[k] = dict(kern_total=m.count_params(), kern=kern, stateful_total=s.count_params(), stateful=st)
    print(k, "kernelized params", m.count_params(), "stateful params", s.count_params())
json.dump(out, open(os.path.join(os.path.dirname(__file__), "models.json"), "w"), indent=1)
