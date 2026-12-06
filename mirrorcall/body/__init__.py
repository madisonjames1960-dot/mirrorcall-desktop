"""Full body: your recorded videos give the body (real pixels), your live face drives the face.

- clips.py   : prepare and check recorded videos (sitting, raise hand, wave)
- pose.py    : body tracking (MediaPipe Pose, bundled model, works offline) and gesture detection
- player.py  : plays the right video at the right moment, with smooth hand-overs
The FullBodyEngine (engines/full_body.py) puts the live-animated face onto the playing video.
"""
