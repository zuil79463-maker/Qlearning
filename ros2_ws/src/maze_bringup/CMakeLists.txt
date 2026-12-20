cmake_minimum_required(VERSION 3.8)
project(maze_bringup)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS scripts/maze_policy_controller scripts/maze_lidar_points scripts/export_maze_map
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../../../RobotWork/assets/
  DESTINATION share/${PROJECT_NAME}/assets FILES_MATCHING PATTERN "*.png")
# Keep src/maze.yaml as the single editable source of the maze.
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../maze.yaml
  DESTINATION share/${PROJECT_NAME}/config)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(maze_geometry test/test_geometry.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR})
  ament_add_pytest_test(discrete_actions test/test_discrete.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR})
  ament_add_pytest_test(model_policy test/test_policy.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR})
endif()
ament_package()
