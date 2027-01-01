import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand,
                          VehicleLocalPosition, VehicleStatus)

ALTITUDE = 1.5       # m above the start point
MAX_V = 0.3          # m/s
MAX_W = 1.0          # rad/s
CMD_TIMEOUT = 0.5    # s
NAN = float('nan')


def clamp(v, limit):
    return max(-limit, min(limit, v)) if math.isfinite(v) else 0.0


class CmdVelToPX4(Node):
    def __init__(self):
        super().__init__('cmd_vel_to_px4')
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)

        self.offboard_pub = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', qos)
        self.setpoint_pub = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos)
        self.command_pub = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', qos)
        self.ready_pub = self.create_publisher(Bool, '/drone_ready', 10)

        self.create_subscription(Twist, '/cmd_vel', self.cmd_callback, 10)
        self.create_subscription(VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1', self.pos_callback, qos)
        self.create_subscription(VehicleStatus, '/fmu/out/vehicle_status_v1', self.status_callback, qos)

        self.pos = None
        self.status = None
        self.pos_time = 0.0
        self.cmd = Twist()
        self.cmd_time = 0.0
        self.state = 'WAIT'
        self.t_state = 0.0
        self.last_request = 0.0
        self.tries = 0
        self.home = None          # (x, y, z, heading)
        self.create_timer(0.05, self.loop)   # 20 Hz

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def stamp(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def cmd_callback(self, msg):
        self.cmd, self.cmd_time = msg, self.now()

    def pos_callback(self, msg):
        if msg.xy_valid and msg.z_valid:
            self.pos, self.pos_time = msg, self.now()

    def status_callback(self, msg):
        self.status = msg

    def set_state(self, state):
        self.state, self.t_state = state, self.now()
        self.get_logger().info(f'-> {state}')

    def loop(self):
        ready = Bool()
        ready.data = self.state == 'FLY'
        self.ready_pub.publish(ready)

        if self.state == 'ABORTED':
            return
        if self.pos is None or self.status is None:
            self.get_logger().warn('Waiting for position and status...', throttle_duration_sec=2.0)
            return

        now = self.now()
        armed = self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        offboard = self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD

        if self.state == 'WAIT':
            p = self.pos
            self.home = (p.x, p.y, p.z, p.heading)
            self.set_state('STREAM')

        x0, y0, z0, yaw0 = self.home
        z_target = z0 - ALTITUDE        # NED: up is negative

        if self.state in ('STREAM', 'ARMING'):
            self.publish_mode(use_position=True, use_velocity=False)
            self.publish_setpoint([x0, y0, z_target], [NAN] * 3, yaw0, NAN)
            if self.state == 'STREAM':
                if now - self.t_state > 2.0:
                    self.set_state('ARMING')
            elif armed and offboard:
                self.set_state('CLIMB')
            elif now - self.last_request > 1.0:
                self.last_request = now
                self.tries += 1
                if self.tries > 15:
                    self.get_logger().error('Could not arm. Check the preflight messages.')
                    self.set_state('ABORTED')
                    return
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            return

        if not (armed and offboard):
            self.get_logger().warn('Disarmed or mode changed: giving up control')
            self.set_state('ABORTED')
            return

        if self.state == 'CLIMB':
            self.publish_mode(use_position=True, use_velocity=False)
            self.publish_setpoint([x0, y0, z_target], [NAN] * 3, yaw0, NAN)
            if abs(self.pos.z - z_target) < 0.2:
                self.set_state('FLY')
            return

        # FLY: pure velocity control (position = [NAN, NAN, NAN])
        self.publish_mode(use_position=False, use_velocity=True)
        fresh = now - self.cmd_time < CMD_TIMEOUT and now - self.pos_time < 0.5
        fwd = clamp(self.cmd.linear.x, MAX_V) if fresh else 0.0
        right = -clamp(self.cmd.linear.y, MAX_V) if fresh else 0.0
        turn = -clamp(self.cmd.angular.z, MAX_W) if fresh else 0.0
        yaw = self.pos.heading
        vn = fwd * math.cos(yaw) - right * math.sin(yaw)
        ve = fwd * math.sin(yaw) + right * math.cos(yaw)
        # simple P-controller on altitude to produce vz (NED: negative is up)
        vz = clamp(1.0 * (z_target - self.pos.z), 0.5)
        self.publish_setpoint([NAN, NAN, NAN], [vn, ve, vz], NAN, turn)

    def publish_mode(self, use_position=True, use_velocity=False):
        msg = OffboardControlMode()
        msg.position = use_position
        msg.velocity = use_velocity
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = self.stamp()
        self.offboard_pub.publish(msg)

    def publish_setpoint(self, position, velocity, yaw, yawspeed):
        msg = TrajectorySetpoint()
        msg.position, msg.velocity = position, velocity
        msg.yaw, msg.yawspeed = yaw, yawspeed
        msg.timestamp = self.stamp()
        self.setpoint_pub.publish(msg)

    def command(self, command, p1=0.0, p2=0.0):
        msg = VehicleCommand()
        msg.command, msg.param1, msg.param2 = command, p1, p2
        msg.target_system, msg.target_component = 1, 1
        msg.source_system, msg.source_component = 1, 1
        msg.from_external = True
        msg.timestamp = self.stamp()
        self.command_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelToPX4()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()