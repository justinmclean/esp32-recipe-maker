# PlatformIO extra script: adds a "upload_model" target that flashes model/model.bin
# into the "model" partition, at the build target's custom_model_offset.
#   pio run -e <env> -t upload_model
Import("env")
import os

# Where the model goes in flash: the build target's custom_model_offset (see platformio.ini).
MODEL_OFFSET = env.GetProjectOption("custom_model_offset", "0x790000")
model_path = os.path.join(env.subst("$PROJECT_DIR"), "model", "model.bin")

def upload_model(source, target, env):
    if not os.path.isfile(model_path):
        print("model/model.bin not found")
        env.Exit(1)
    env.AutodetectUploadPort()
    cmd = ('"$UPLOADER" --chip esp32s3 --port "$UPLOAD_PORT" --baud 921600 '
           'write_flash %s "%s"' % (MODEL_OFFSET, model_path))
    return env.Execute(env.VerboseAction(cmd, "Flashing model.bin to " + MODEL_OFFSET))

env.AddCustomTarget("upload_model", None, upload_model,
                    title="Upload model", description="Flash model.bin to the model partition")
