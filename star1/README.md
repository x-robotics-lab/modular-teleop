# Usage

For both of the Star 1 onboard PC (high-level control) and external PC (high-level controller), please follow the instruction in [ros2_sdk](ros2_sdk/README.md) to build the ros2 package.

## Star 1 onboard controller (low-level whole-body controller)

```bash
ssh developer@192.168.8.100 -p 2222
(password: developer)
```

1. Source ROS2 environment
```bash
source ./ros2_sdk/install/setup.bash
```

1. Launch control sdk
```bash
ros2 service call /dynamic_launch xbot_common_interfaces/srv/DynamicLaunch \
"app_name: '' 
sync_control: false 
launch_mode: 'pd'"

```
2. Switch robot to ready state
```bash
ros2 service call /ready_service std_srvs/srv/Trigger {}   
```
3. Launch the controller:
```bash
python ./controller_100hz.py
```

## External PC (high-level controller)
1. Source ROS2 environment
```bash
source ./ros2_sdk/install/setup.bash
```

2. Enter `hato` directory
```bash
cd ../hato
```

3. Run high-level controller
```bash
python ../star1/controller_20hz.py    # teleop
python ../star1/deploy_20hz.py        # BC/DP/CP policy deployment
```
