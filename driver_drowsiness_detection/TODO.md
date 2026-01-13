# TODO for Driver Drowsiness Detection Fixes

- [x] Add flags for alert states: eye_alert_playing, neck_alert_playing, seat_belt_alert_triggered
- [x] Modify eyes closed logic: Start continuous sound and timer immediately when eyes close. Stop sound if eyes open. At 15 sec if still closed, stop sound and send email.
- [x] Modify neck abnormal logic: Same as eyes.
- [x] Modify seat belt logic: Play sound once when detected off.
- [x] Remove old alert timings (3 sec for eyes, 5 sec for neck).
- [x] Test the code by running it.
- [x] Update this TODO.md to mark tasks as completed.
