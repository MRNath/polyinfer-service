import nvidia.dali.fn as fn
import nvidia.dali.types as types
from nvidia.dali.plugin.triton import autoserialize
from nvidia.dali.pipeline import pipeline_def

@autoserialize
@pipeline_def(batch_size=4, num_threads=4)
def dali_pipeline():
    # Input
    raw_image = fn.external_source(name="RAW_IMAGE", device="cpu")
    
    # Decode
    images = fn.decoders.image(raw_image, device="mixed", output_type=types.RGB)
    
    # Resize (Letterbox)
    # Resize keeping aspect ratio so that the longer side is at most 640
    images = fn.resize(images, size=[640, 640], mode="not_larger")
    
    # Pad to 640x640 on height and width axes (axes 0 and 1 for HWC layout)
    # Note: align must be integers (alignment in pixels), not floats
    images = fn.pad(images, fill_value=114, shape=[640, 640, 3])
    
    # Normalize (0-255 -> 0-1) and convert to CHW
    images = fn.crop_mirror_normalize(
        images,
        dtype=types.FLOAT,
        output_layout="CHW",
        mean=[0.0, 0.0, 0.0],
        std=[255.0, 255.0, 255.0]
    )
    
    return images
