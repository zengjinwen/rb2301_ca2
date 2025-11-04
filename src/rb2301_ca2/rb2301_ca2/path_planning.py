import numpy as np
import heapq
import rclpy
from rclpy.node import Node
from rclpy.logging import set_logger_level, LoggingSeverity

from rclpy.qos import (
    ReliabilityPolicy,
    QoSProfile,
)
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from PIL import Image
from geometry_msgs.msg import Twist
from queue import PriorityQueue


np.set_printoptions(
    2, suppress=True, threshold=np.inf
)  # Print numpy arrays to specified d.p., suppress scientific notation (e.g. 1e-5), and do not truncate

set_logger_level("waypoint", level=LoggingSeverity.DEBUG) # Configure to either LoggingSeverity.INFO or LoggingSeverity.DEBUG  

is_simulation = False# Remember to configure this to False if testing for the real lab setup
if is_simulation:
    max_translate_velocity = 1.4
else:
    max_translate_velocity = 0.3 # Please keep this in place; 0.3m/s is more than fast enough 

occupancy_grid_resolution = 0.2

sim_goal_list = [(3.4, -3.6), (3.2, 0.2), (2.4, -3.6), (-0.4, -3.8)]
sim_grid_start = (-1.0, -5.0)

irl_goal_list = [(2.1, -1.7), (2.3, -0.3), (1.5, -1.7), (0.3, -1.7)]
irl_grid_start = (0.1, -1.9)


class WaypointNode(Node):
    '''Node to calculate path and move robot towards given goal_coordinates, using pose info from either gazebo odometer or optitrack'''
    def __init__(self, map_array:np.array, goal_list:list, is_simulation:bool=True):
        super().__init__('waypoint')
        self.get_logger().info("Starting WaypointNode")

        self.is_simulation = is_simulation

        # Subscribe to the dynamic_pose topic from Gazebo that publishes ground-truth pose data
        if self.is_simulation:
            self.subscription = self.create_subscription(Odometry, 'odom', self.odometer_callback, 2)
        else:
            qos_profile = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)

            self.map_sub = self.create_subscription( 
                PoseStamped,
                '/vrpn_mocap/bingda_003/pose',
                self.optitrack_callback, 
                qos_profile
                )
            
        self.publisher_ = self.create_publisher(Twist, 'cmd_vel', 10) # Publish to cmd_vel node       
        self.timer = self.create_timer(0.01, self.timer_callback)  # Runs at 20Hz. Can be changed.

        self.goal_list = goal_list 
        self.map_array = map_array
        self.map_list = [tuple(i) for i in map_array]
        map_indices = [[(x,y) for x in range(map_array.shape[0])] for y in range(map_array.shape[1])]
        self.map_list = []
        for row in map_indices:
            for element in row:
                self.map_list.append(element)
        print(self.map_list)
        self.map_drawn = None

        self.goal_list_map = []
        self.pose = None
        self.m_grid = []
        self.path = []
        self.robot_x = 0
        self.robot_y = 0
        self.robot = None
        self.i = 0
        self.waypoints = []
        self.turn = [-90,]
        self.KP_x = 10
        self.KI_x = 5
        self.KI_y = 5
        self.KP_y = 5
        self.KP_heading = 10
        self.bias = 0.1
        self.error_sum_x = 0
        self.error_sum_y = 0
        self.last_error_x = 0
        self.last_error_y = 0
        self.converted_waypoints = []
        self.timer_period = 0.02
        self.error_heading = 0.0
        self.state = 1
        self.target_heading = 0.0
        self.check = 0
        self.intended_heading = 0
        self.errormove_heading = 0
        # self.goal_list = sim_goal_list if is_simulation else irl_goal_list
        self.offset = (lambda: sim_grid_start if is_simulation else irl_grid_start)()
        if is_simulation:
            self.grid = Grid(self.map_array, (-1.0, -5.0), self.goal_list)
            self.start = (int((-1.0+1)*5), int((-5.0+5.0)*5))
        else:
            self.grid = Grid(self.map_array, (0.1, -1.9), self.goal_list)
            self.start = (int((0.1-self.offset[0])*5), int((-1.9-self.offset[1])*5))
        # self.map_conversion()
        self.goal_conversion()
        self.get_logger().debug(f"offset: {self.offset}")
        

        

        

    def goal_conversion(self):
        for i in self.goal_list:
            x = (i[0]-self.offset[0])*5
            y = (i[1]-self.offset[1])*5
            self.goal_list_map.append((int(x)+1,int(y)+1))
        return self.goal_list_map

    # def map_conversion(self):
    #     r = 0
    #     for i in self.map_array:
    #         r += 1
    #         c=0
    #         for j in i:
    #             c +=1
    #             self.m_grid.append((35-r, 30-c))
    #     return self.m_grid    

    def yaw_from_quaternion(self, q):
        '''Returns yaw angle (in rad) for orientation based on given quaternion input q'''
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return np.arctan2(siny_cosp, cosy_cosp)

    def optitrack_callback(self, msg:PoseStamped):
        '''Callback to calculate 2D pose info from Optitrack node. Pose info includes x and y coordinates, as well as heading in degrees.
        This callback will run everytime the rclpy executor spins'''
        x, y = msg.pose.position.x, msg.pose.position.y
        heading = np.rad2deg(self.yaw_from_quaternion(msg.pose.orientation))
        self.pose = np.array((x,y,heading))
        return self.pose

    def odometer_callback(self, msg):
        '''Callback to calculate 2D pose info from Gazebo odomoter. Pose info includes x and y coordinates, as well as heading in degrees.
        This callback will run everytime the rclpy executor spins'''
        latest_pose_msg = msg.pose.pose 
        heading = np.rad2deg(self.yaw_from_quaternion(latest_pose_msg.orientation))
        self.pose = np.array((latest_pose_msg.position.x, latest_pose_msg.position.y, heading))
        return self.pose
    
    def pose_conversion(self):
        self.robot_x = (self.pose[0]-self.offset[0])*5-0.9 #inaccuracy in the pose(not about PID as the error is already below 0.05 )
        self.robot_y = (self.pose[1]-self.offset[1])*5
        self.robot = (int(self.robot_x)+1, int(self.robot_y))
        self.get_logger().debug(f"robot position: {self.robot}")
        return self.robot
    
    # def waypoints_conversion(self):
    #     for i in self.waypoints:
    #         x = i[0]/5-1
    #         y = i[1]/5-5
    #         waypoint = (x,y)
    #         self.converted_waypoints.append(waypoint)

        


        

    def move_2D(self, x:float=0.0, y:float=0.0, turn:float=0.0):
        '''Publishes a Twist message to ROS to move a robot. Inputs are x and y linear velocities, as well as turn (z-axis yaw) angular velocity.'''
        twist_msg = Twist()
        x = np.clip(x, -max_translate_velocity, max_translate_velocity)
        y = np.clip(y, -max_translate_velocity, max_translate_velocity)
        turn = np.clip(turn, -max_translate_velocity*2, max_translate_velocity*2)
        twist_msg.linear.x, twist_msg.linear.y, twist_msg.linear.z = float(x), float(y), 0.0
        twist_msg.angular.x, twist_msg.angular.y, twist_msg.angular.z = 0.0, 0.0, float(turn)
        self.publisher_.publish(twist_msg)

    def set_waypoints(self, waypoints:list):
        '''Set new waypoints when a goal has been reached'''
        self.goal_reached = False
        self.waypoints = waypoints
        self.current_waypoint_idx = 0
    
    def h(self, cell1, cell2):
        x1, y1 = cell1
        x2, y2 = cell2
        return np.sqrt(abs(x1-x2)**2 + abs(y1-y2)**2)
    

    def aStar(self):
        start = self.robot

        self.get_logger().debug(f"starting point: {start}")

        g_score = {cell: float('inf') for cell in self.map_list}
        g_score[start] = 0 
        f_score = {cell: float('inf') for cell in self.map_list}
    
        f_score[start] = self.h(start, self.goal_list_map[0])

        open = PriorityQueue()
        open.put((self.h(start, self.goal_list_map[0]), start))
        aPath =dict()
        # print(self.map_list, f_score, open)

        #self.get_logger().debug(f"put in {(self.h(start, self.goal_list_map[0]), start)}")
        while not open.empty():
            get = open.get()
            #self.get_logger().debug(f"open.get: {get}")
            precell = self.robot
            currcell = get[1]
            # print(currcell, self.goal_list_map[0])
            if currcell == (self.goal_list_map[0]):
                break
            for (dx,dy) in ((0,-1),(0,1),(-1,0),(1,0)):
                # print(0 <= currcell[0]+dx < len(self.map_array),\
                #       0 <= currcell[1]+dy < len(self.map_array[0]),                          
                #       )
                if (0 <= currcell[0]+dx < len(self.map_array)) and \
                   (0 <= currcell[1]+dy < len(self.map_array[0])):
                    print(self.map_array[currcell[0]+dx][currcell[1]+dy])
                    
                if (0 <= currcell[0]+dx < len(self.map_array)) and \
                   (0 <= currcell[1]+dy < len(self.map_array[0])) and \
                   self.map_array[currcell[0]+dx][currcell[1]+dy] == 0:
                    # print(self.map_array[currcell[0]+dx][currcell[1]+dy])

                    childCell = (currcell[0]+dx , currcell[1]+dy)
                    if precell[0] == currcell[0] == childCell[0]:
                        new_g = g_score[currcell]+1
                    elif precell[1] == currcell[1] == childCell[1]:
                        new_g = g_score[currcell]+1
                    else:
                        new_g = g_score[currcell]+5
                    new_f = new_g + self.h(childCell, self.goal_list_map[0])
                    print(new_f, f_score[childCell], new_f < f_score[childCell])
                    if new_f < f_score[childCell]:
                        g_score[childCell] = new_g
                        f_score[childCell] = new_f
                        open.put((new_f, childCell))
                        print("YES", aPath, currcell)
                        aPath[childCell] = currcell
                    precell = currcell
        #self.get_logger().debug(f"Path dictionary: {aPath}")
        cell =  self.goal_list_map[0]
        fwdpath = [cell,]
        print(aPath)
        while cell!= start:
            parent = aPath[cell]
            fwdpath.append(parent)
            cell = parent
        self.path = fwdpath[::-1]

        self.get_logger().debug(f"Goal list: {self.goal_list_map}")

        return self.path    
                
        self.path = list(fwd.values())
        return self.path
 




    def timer_callback(self):
        """Controller loop. Insert path planning and PID control logic here"""
        if self.pose is None:
            return # Does not run if no pose received from Odom or Optitrack
        self.pose_conversion()
        self.get_logger().debug(f"Pose: {self.pose}")
        # self.move_2D(0.5)
        #print(self.m_grid)
    
        # if not self.map_drawn:
        #     self.grid.draw_grid_map(path = self.path, waypoints=self.goal_list_map)
        #     self.map_drawn = True

        
        if self.waypoints == []:
            # self.waypoint = []
            self.i= 0
            self.aStar()
            for i in range(len(self.path)-3):
                if abs(self.path[i+1][0] - self.path[i][0]) != abs(self.path[i+2][0] -self.path[i+1][0]):
                    self.waypoints.append(self.path[i+1])    
            self.waypoints.append(self.goal_list_map[0]) 
            self.goal_list_map.remove(self.goal_list_map[0])  
            # robotpos = 0
            # for i in range(len(self.waypoints)-1):
            #     if self.waypoints[i][0] ==self.waypoints[i+1][0]:
            #         if self.waypoints[i][1] < self.waypoints[i+1][1]:
            #             if robotpos% == 0:
            #                 turn = 90
            #                 self.turn.append(turn)
            #             if robotpos == 90:
            #                 turn =180
            #                 robotpos += 180

            #         elif self.waypoints[i][]
            #             turn = -90
            #             robotpos -=90
            #             self.turn.append(turn+robotpos)
            #     else:
            #         if self.waypoints[i][0] >self.waypoints[i+1][0] and robotpos ==90 :
            #             turn = 90
            #             robotpos +=90
            #             self.turn.append(turn+robotpos)
            #         else:
            #             turn = -90 
            #             robotpos -= 90
            #             self.turn.append(turn+robotpos)   

                
                     
            self.grid.draw_grid_map(path = self.path, waypoints=self.waypoints)
            print(self.path)
        # if self.converted_waypoints == [] :
        #     self.waypoints_conversion()
        # else: 
        self.error_x = self.waypoints[0][0]-self.robot_x 
        self.error_y = self.waypoints[0][1]-self.robot_y
        if self.state == 1:
            if np.abs(self.error_x) < np.abs(self.error_y):
                if self.error_y<0:
                    self.target_heading = -90
                else:
                    self.target_heading = 90
            else: 
                if self.error_x <0:
                    self.target_heading = 180
                else:
                    self.target_heading = 0            
            
            print(f'self.target_heading{self.target_heading}')
            self.error_heading = self.target_heading - self.pose[2]
            if np.abs(self.error_heading) > 180:
                if self.error_heading > 0:
                    self.error_heading  -= 360
                else:
                    self.error_heading  += 360
            print(f'self.error_heading{self.error_heading}, error x{self.error_x},error y ={self.error_y}')
            move_heading = self.KP_heading*self.error_heading
            self.move_2D(0.0,0.0,move_heading)
            
            if -1<self.error_heading< 1:
                self.state = 0
                self.intended_heading = self.target_heading if 0<= self.target_heading <=180 else self.target_heading + 360
        else:

            
            # self.error_heading = self.turn[0] - self.pose[2]
            # self.error_sum_x += (self.waypoints[0][0]-self.robot_x )* self.timer_period
            # self.error_sum_y += (self.waypoints[0][1]-self.robot_y )*self.timer_period
            move_x = self.KP_x*self.error_x
            move_y = self.KP_y*self.error_y
            # move_heading = self.KP_heading*self.error_heading
            # if -0.1 <= move_x <= 0.1:
            #         move_x = 0
            
            
            mapmove_x = move_x
            mapmove_y = move_y
            if np.abs(self.pose[2]) <5.0:
                move_x = mapmove_x
                self.check = 1 #x
            elif 85<self.pose[2]<95:
                move_x = mapmove_y
                move_y = -mapmove_x
                self.check = 2 #y
            elif 175<self.pose[2]<185 or -185<self.pose[2]<-175:
                move_x = -mapmove_x
                move_y = -mapmove_y
                self.check = 3 #-x
            else:
                move_x = -mapmove_y    
                move_y = mapmove_x
                self.check = 4 #-y
            print(f'robot heading = {self.pose[2]}, move_x ={move_x} ')
            
            if 0.5>= move_x > 0.1:
                move_x = 0.5
            elif -0.5>= move_x > -0.1:
                move_x = -0.5
            elif move_x > 2:
                move_x = 2
            elif move_x < -2:
                move_x = -2
            else:
                move_x = move_x
        
            # if -0.1 <=move_y <= 0.1:
            #     move_y = 0
            if 0.5>= move_y > 0.1:
                move_y = 0.5
            elif -0.5>= move_y > -0.1:
                move_y = -0.5
            elif move_y > 2:
                move_y = 2
            elif move_y < -2:
                move_y = -2
            else:
                move_y = move_y   
            # if self.robot == (5, 25):
            #     self.move_2D(0.0,0.0, move_heading)
            #     if -0.02<self.error_heading<0.02:
            #         self.turn.remove(self.turn[0])
            #         self.move_2D(move_x, 0.0,0.0)
            self.errormove_heading = self.intended_heading - self.pose[2]
            print(f'intended heading{self.intended_heading}')
            # if abs(self.errormove_heading) > 3:
            
            # # if self.errormove_heading<-1 or self.errormove_heading>1:
            #     move_heading = self.KP_heading*self.errormove_heading
            #     self.move_2D(0.0, 0.0, move_heading)
            # else:
            self.move_2D(move_x, 0.0, 0.0)
            print(f'converted waypoints{self.converted_waypoints}, error x{self.error_x},error y ={self.error_y}')
            
            
            print(f"i ={self.i}")
        ###### INSERT CODE HERE ######
        
        # if self.waypoints[0][0]-0.2 <self.robot_x < self.waypoints[0][0] +0.2 and self.waypoints[0][1]-0.2 <self.robot_y < self.waypoints[0][1] +0.2:
            # self.move_2D(0.0,0.0,move_heading)
            # if -0.02<self.error_heading<0.02:
            # self.turn.remove(self.turn[0])
        if self.check == 1 or self.check == 3:
            if np.abs(self.error_x)<0.2:
                self.i += 1
                self.waypoints.remove(self.waypoints[0])
                self.get_logger().debug(f"waypoints: {self.waypoints}") 
                self.state = 1
                self.check = 0
            else: 
                pass    
        elif self.check ==2 or self.check == 4:
            if np.abs(self.error_y)<0.2:
                self.i += 1
                self.waypoints.remove(self.waypoints[0])
                self.get_logger().debug(f"waypoints: {self.waypoints}") 
                self.state = 1
                self.check = 0

            else: 
                pass  
        else:
            pass
            
            
 
        print(f"self.state = {self.state}")    
        
            


        
        

            
        

    

        # else:
        #     self.move_2D(move_x, move_y, 0.0)

        




        
        
        ###### INSERT CODE HERE ######
   

class Grid():
    '''
    Grid class to use with occupancy grid. Contains the following functions:
        check_grid_validity : Uses flood fill to check if there's a valid path from start to goal position
        draw_grid_map : Creates a colour image of the grid, as well as waypoints and full solution path if given.

    __init__ input Args:
        grid_array : 2D numpy array representing the occupancy grid
        starting_position : tuple of starting indices within the numpy array
        goal_position : tuple of goal indices within the numpy array. Works with negative indices as well
    '''
    def __init__(self, grid_array:np.array=np.array([]), starting_position:tuple=(0,0), goal_position:tuple=(-1,-1)):
        self.grid = grid_array
        self.shape = self.grid.shape
        self.starting_position = starting_position

        # If goal position given with negative index, need to convert to +ve
        for goal in goal_position:
            if goal[0] < 0:
                goal_x = self.shape[0] + goal[0]
            else:
                goal_x = goal[0]
            if goal[1] < 0:
                goal_y = self.shape[1] + goal[1]
            else:
                goal_y = goal[1]   

        self.goal_position = (goal_x, goal_y)

    def check_grid_validity(self):
        '''Use flood fill to check if there's a viable path between start and goal positions'''
        grid = self.grid.copy()
        flood_stack = [(self.goal_position[0], self.goal_position[1])]
        while flood_stack:
            tile = flood_stack[0]
            del flood_stack[0]
            try:
                next_tile = (tile[0]+1, tile[1])
                if grid[next_tile] == 0:
                    grid[next_tile] = 1
                    flood_stack.append(next_tile)
            except:pass
            try:
                next_tile = (tile[0]-1, tile[1])
                if grid[next_tile] == 0:
                    grid[next_tile] = 1
                    flood_stack.append(next_tile)
            except:pass
            try:
                next_tile = (tile[0], tile[1]+1)
                if grid[next_tile] == 0:
                    grid[next_tile] = 1
                    flood_stack.append(next_tile)
            except:pass
            try:
                next_tile = (tile[0], tile[1]-1)
                if grid[next_tile] == 0:
                    grid[next_tile] = 1
                    flood_stack.append(next_tile)
            except:pass
        if grid[self.starting_position] == 1: # Means the flood is able to reach starting position from the ending position
            return True
        else:
            return False

    def draw_grid_map(self, waypoints:list=(), path:list=(), obstacle_threshold:float=50):
        '''Creates an image of the maze and path taken. Maze walls in blue, empty space in white, path taken in green and waypoints in red

        Args:
            waypoints : list (or other iterable) of tuple coordinates representing all the grid indices for the waypoints. Will be represented in red, takes precedence over path
            path : list (or other iterable) of tuple coordinates representing all the grid indices forming the solution path. Will be represented in green
            obstacle_threshold : Optional float to indicate threshhold for whether a grid is considered occupied. Not important for ca2             
        '''
        image_grid = np.ones((self.grid.shape[0],self.grid.shape[1],3), dtype=np.uint8)
        image_grid[self.grid <= obstacle_threshold] = (255,255,255)
        image_grid[self.grid > obstacle_threshold] = (0,0,255)

        for x, y in path:
            image_grid[x][y] = (0,255,0)

        for point in waypoints:
            image_grid[point] = (255,0,0)

        image_grid = np.flip(image_grid, axis=1)[::-1]
        img = Image.fromarray(image_grid, 'RGB')

        # Resize image
        base_width = 500
        wpercent = (base_width / float(img.size[0]))
        hsize = int((float(img.size[1]) * float(wpercent)))
        img = img.resize((base_width, hsize), Image.Resampling.NEAREST)

        img.show()


def main(args=None):
    global is_simulation
    print("Starting path planning")
    rclpy.init(args=args)

    # Load the proper occupancy grid numpy array
    import os
    filepath = os.path.dirname(os.path.realpath(__file__))
    if is_simulation:
        map_array = np.load(filepath + '/ca2_sim_map.npy', allow_pickle=True)
        waypoint = WaypointNode(map_array, sim_goal_list, is_simulation)
    else:
        map_array = np.load(filepath + '/ca2_irl_map.npy', allow_pickle=True)
        waypoint = WaypointNode(map_array, irl_goal_list, is_simulation)

    # Start spinning the waypoint node and only stop once SystemExit error is raised within the node callback
    try:
        rclpy.spin(waypoint)
    except SystemExit:
        print("Shutting down")

    waypoint.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()