# ArmGS (vendored, minimal subset)

来源: https://github.com/xiaozhuABCD1234/ArmGS
commit: f5f7af6

只拷了离线手眼标定所需的最小文件：
- include/armgs/hand_eye.hpp, calibration_io.hpp
- src/hand_eye.cpp, calibration_io.cpp
- apps/calibrate.cpp
- tests/hand_eye.cpp, support.cpp, support.hpp

本工作区在其上做了后续修改（Stage 2 起），详见 git log。
原始仓库未改动；如需同步上游，请重新从上面 commit 核对差异。
