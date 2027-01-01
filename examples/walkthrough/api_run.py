import tfbrain as tf

path = "soil/soil.tfb"
model = tf.TFBrain.load(path)
model.save("python-copy.tfb")
model.export("python-export")
out, trace, folder = tf.run(path, "soil/history.csv",
    "soil/sunshine.csv", log="full", root="python-runs", run_id="api01")
print(out.iloc[8], folder)
print(tf.evaluate(folder, "soil/measured.csv"))
print(tf.replay(folder, path))
