import numpy as np
import pytest
from audit_preprocessing import inspect_frames
from lipread.common import load_config


def test_static_dark_clip_is_flagged_without_modifying_or_rejecting_it():
    frames=np.zeros((16,32,64),np.uint8)
    result=inspect_frames(frames,load_config())
    assert result['mean_absolute_frame_change']==0
    assert len(result['warnings'])==3
    assert frames.shape==(16,32,64) and not frames.any()


def test_motion_subtraction_does_not_wrap_uint8_and_wrong_shape_rejected():
    frames=np.zeros((16,32,64),np.uint8);frames[1::2]=255
    result=inspect_frames(frames,load_config())
    assert result['mean_absolute_frame_change']==255
    with pytest.raises(ValueError):inspect_frames(frames[:8],load_config())
