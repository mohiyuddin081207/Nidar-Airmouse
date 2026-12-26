import math
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist, PoseStamped
from std_msgs.msg import Bool
from mavros_msgs.msg import State, PositionTarget
from mavros_msgs.srv import SetMode, CommandBool, CommandTOL

ALTITUDE = 1.5       # m above the start point
MAX_V = 0.3          # m/s
MAX_W = 1.0          # rad/s
CMD_TIMEOUT = 0.5    # s


def clamp(v, limit):
    return max(-limit, min(limit, v)) if math.isfinite(v) else 0.0


class CmdVelToArdu(Node):
    def __init__(self):
        super().__init__('cmd_vel_to_ardu')
        self.setpoint_pub = self.create_publisher(PositionTarget, '/mavros/setpoint_raw/local', 10)
        self.ready_pub = self.create_publisher(Bool, '/drone_ready', 10)
        self.create_subscription(Twist, '/cmd_vel', self.cmd_callback, 10)
        self.create_subscription(State, '/mavros/state', self.state_callback, 10)
        self.create_subscription(PoseStamped, '/mavros/local_position/pose',
                                 self.pose_callback, qos_profile_sensor_data)

        self.mode_cli = self.create_client(SetMode, '/mavros/set_mode')
        self.arm_cli = self.create_client(CommandBool, '/mavros/cmd/arming')
        self.takeoff_cli = self.create_client(CommandTOL, '/mavros/cmd/takeoff')

        self.fcu = State()
        self.z = None
        self.z0 = 0.0
        self.pose_time = 0.0
        self.cmd = Twist()
        self.cmd_time = 0.0
        self.state = 'WAIT'
        self.last_request = 0.0
        self.tries = 0
        self.takeoff_future = None
        self.create_timer(0.05, self.loop)

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def cmd_callback(self, msg):
        self.cmd, self.cmd_time = msg, self.now()

    def state_callback(self, msg):
        self.fcu = msg

    def pose_callback(self, msg):
        self.z, self.pose_time = msg.pose.position.z, self.now()      # ENU: up is positive

    def set_state(self, state):
        self.state = state
        self.get_logger().info(f'-> {state}')

    def loop(self):
        ready = Bool()
        ready.data = self.state == 'FLY'
        self.ready_pub.publish(ready)

        if self.state == 'ABORTED':
            return
        if not self.fcu.connected or self.z is None:
            self.get_logger().warn('Waiting for FCU and position...', throttle_duration_sec=2.0)
            return

        now = self.now()
        guided = self.fcu.mode == 'GUIDED'

        if self.state == 'WAIT':
            self.z0 = self.z
            self.set_state('START')

        if self.state == 'START':
            self.start_step(now, guided)
            return

        if not (self.fcu.armed and guided):
            self.get_logger().warn('Disarmed or mode changed: giving up control')
            self.set_state('ABORTED')
            return

        error = self.z0 + ALTITUDE - self.z
        if self.state == 'CLIMB':
            if abs(error) < 0.2:
                self.set_state('FLY')
            return

        # FLY: MAVROS body frame takes ROS axes (x forward, y left, z up, turn CCW)
        fresh = now - self.cmd_time < CMD_TIMEOUT and now - self.pose_time < 0.5
        msg = PositionTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.coordinate_frame = PositionTarget.FRAME_BODY_NED
        msg.type_mask = (PositionTarget.IGNORE_PX | PositionTarget.IGNORE_PY | PositionTarget.IGNORE_PZ
                         | PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY
                         | PositionTarget.IGNORE_AFZ | PositionTarget.IGNORE_YAW)
        msg.velocity.x = clamp(self.cmd.linear.x, MAX_V) if fresh else 0.0
        msg.velocity.y = clamp(self.cmd.linear.y, MAX_V) if fresh else 0.0
        msg.velocity.z = clamp(0.8 * error, 0.3) if now - self.pose_time < 0.5 else 0.0
        msg.yaw_rate = clamp(self.cmd.angular.z, MAX_W) if fresh else 0.0
        self.setpoint_pub.publish(msg)

    def start_step(self, now, guided):
        """GUIDED -> arm -> takeoff, one request at a time."""
        if self.takeoff_future is not None and self.takeoff_future.done():
            result = self.takeoff_future.result()
            self.takeoff_future = None
            if result is not None and result.success:
                self.set_state('CLIMB')
                return

        if now - self.last_request < 2.0:
            return
        self.last_request = now
        self.tries += 1
        if self.tries > 20:
            self.get_logger().error('Takeoff failed. Check the ArduPilot messages.')
            self.set_state('ABORTED')
            return

        if not guided:
            req = SetMode.Request()
            req.custom_mode = 'GUIDED'
            self.mode_cli.call_async(req)
        elif not self.fcu.armed:
            req = CommandBool.Request()
            req.value = True
            self.arm_cli.call_async(req)
        else:
            req = CommandTOL.Request()
            req.altitude = ALTITUDE
            self.takeoff_future = self.takeoff_cli.call_async(req)


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelToArdu()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()