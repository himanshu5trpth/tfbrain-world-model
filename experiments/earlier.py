"""Two studies of the first version of TFBrain (tfbrain_wm/tfbrain.py).   python earlier.py labels --out DIR world=lotka seed=100
labels   30 to 3,000 labelled rows, trained jointly or on the labels only        history   five encoders, with the speeds hidden from the sensors"""
import pipeline as P
from pipeline import B
def labels(c, base, world, seed): return B.method(world, seed, c)
def history(c, base, world, seed, kind): return B.encoder(world, seed, c, kind)
if __name__ == "__main__": P.main(globals())
