cmake_minimum_required(VERSION 3.0.2)
project(uav_vln_ego_bridge)

find_package(catkin REQUIRED)

catkin_package()

catkin_install_python(PROGRAMS scripts/ego_tcp_bridge.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
