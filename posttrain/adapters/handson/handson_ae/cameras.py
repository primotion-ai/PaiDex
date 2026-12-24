CAMERAS=('front','wrist_left','wrist_right')
def contract(data):
    keys=tuple(data['video_keys'])
    assert keys==tuple('observation.images.'+k for k in CAMERAS) and data['image_size']==256
    return keys,256
