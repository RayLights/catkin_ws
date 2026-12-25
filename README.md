# catkin_ws

ROS 1 node that runs the DAVE-2 steering model on perturbed camera images from a bag file.

`src/thesis_new/src/perturbed_driver_node.py` goes through 14 image perturbations with 5 levels each. For every image it applies the perturbation, publishes the image and the steering value, and saves both.

## Run

1. Install ROS Noetic, TensorFlow/Keras and [PerturbationDrive](https://github.com/RayLights/perturbation-drive).
2. Put the model at `~/catkin_ws/src/thesis_new/src/final.h5`, or change `MODEL_PATH`.
3. Start the node: `python3 src/thesis_new/src/perturbed_driver_node.py`
4. Play the bag file 70 times, once for each perturbation and level. When no image comes for 1.5 seconds, the node goes to the next level.

Results are in `~/catkin_ws/dave2_results/run_<perturbation>/`: a `log.csv` and the images.

| Topic | Direction |
|---|---|
| `/gmsl_camera/front_narrow/image_raw` | input |
| `/gmsl_camera/front_narrow/perturbed` | output, image |
| `/cmd/steering_target1` | output, steering value |
