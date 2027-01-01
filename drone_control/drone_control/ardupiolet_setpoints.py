#!/usr/bin/env python3
# ardu_control.py
#
# WAITING -> READY --/start_mission--> STARTING -> CLIMB -> FLY --/land--> LANDING -> LANDED
# Nothing arms until you call /start_mission.  /estop lands from any state.
# Services: /start_mission  /land  /estop       Status: /drone_status
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import PoseStamped, Twist
from geographic_msgs.msg import GeoPointStamped
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, CommandTOL, MessageInterval, SetMode

ALTITUDE = 1.5       # m
MAX_V = 0.3          # m/s
MAX_W = 1.0          # rad/s
CMD_TIMEOUT = 0.5    # s
START_TIMEOUT = 40.0 # s, give up if not flying by then
ORIGIN = (-35.3632621, 149.1652374, 584.0)   # lat, lon, alt: only used without GPS


def clamp(v, limit):
    return max(-limit, min(limit, v)) if math.isfinite(v) else 0.0


class ArduControl(Node):
    def __init__(self):
        super().__init__('ardu_control')
        self.ready_pub = self.create_publisher(Bool, '/drone_ready', 10)
        self.vel_pub = self.create_publisher(Twist, 'setpoint_velocity/cmd_vel_unstamped', 10)
        self.create_subscription(State, 'state', self.state_cb, 10)
        self.create_subscription(PoseStamped, 'local_position/pose', self.pose_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Twist, '/cmd_vel', self.cmd_cb, 10)
        self.mode_cli = self.create_client(SetMode, 'set_mode')
        self.arm_cli = self.create_client(CommandBool, 'cmd/arming')
        self.takeoff_cli = self.create_client(CommandTOL, 'cmd/takeoff')

        self.status_pub = self.create_publisher(String, '/drone_status', 10)
        self.origin_pub = self.create_publisher(GeoPointStamped, 'global_position/set_gp_origin', 10)
        self.interval_cli = self.create_client(MessageInterval, 'set_message_interval')
        self.create_service(Trigger, '/start_mission', self.start_srv)
        self.create_service(Trigger, '/land', self.land_srv)
        self.create_service(Trigger, '/estop', self.estop_srv)
        self.start_time = 0.0
        self.status = ''
        self.last_setup = 0.0

        self.fcu = State()
        self.pose = None
        self.pose_time = 0.0
        self.cmd = Twist()
        self.cmd_time = 0.0
        self.phase = 'IDLE'
        self.last_request = 0.0
        self.create_timer(0.05, self.loop)   # 20 Hz

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def state_cb(self, msg):
        self.fcu = msg

    def pose_cb(self, msg):
        self.pose, self.pose_time = msg.pose, self.now()

    def cmd_cb(self, msg):
        self.cmd, self.cmd_time = msg, self.now()

    def set_phase(self, phase):
        self.phase = phase
        self.get_logger().info(f'-> {phase}')

    def not_ready_reason(self):
        if not self.fcu.connected:
            return 'no flight controller'
        if self.pose is None or self.now() - self.pose_time > 1.0:
            return 'no position'
        return ''

    def report(self):
        if self.phase == 'IDLE':
            why = self.not_ready_reason()
            text = f'WAITING: {why}' if why else 'READY: call /start_mission'
        else:
            text = self.phase
        self.status_pub.publish(String(data=text))
        if text != self.status:
            self.status = text
            self.get_logger().info(f'STATUS {text}')

    def setup_fcu(self):
        """Ask for attitude (30) and position (32); send the origin until a position arrives."""
        if not self.fcu.connected or self.now() - self.last_setup < 3.0:
            return
        self.last_setup = self.now()
        if self.interval_cli.service_is_ready():
            for msg_id in (1,30, 32,147):
                self.interval_cli.call_async(
                    MessageInterval.Request(message_id=msg_id, message_rate=20.0))
        if self.pose is None:
            origin = GeoPointStamped()
            origin.position.latitude, origin.position.longitude, origin.position.altitude = ORIGIN
            self.origin_pub.publish(origin)

    # ---------------- services ----------------
    def start_srv(self, _, res):
        why = self.not_ready_reason()
        if self.phase not in ('IDLE', 'LANDED', 'ABORTED'):
            why = f'busy: {self.phase}'
        elif self.fcu.armed:
            why = 'already armed'
        res.success, res.message = not why, why or 'starting'
        if not why:
            self.start_time, self.last_request = self.now(), 0.0
            self.set_phase('STARTING')
        return res

    def start_landing(self, why):
        self.get_logger().warn(f'Landing: {why}')
        self.set_phase('LANDING')
        self.mode_cli.call_async(SetMode.Request(custom_mode='LAND'))
        self.last_request = self.now()

    def land_srv(self, _, res):
        res.success = self.phase in ('STARTING', 'CLIMB', 'FLY')
        res.message = 'landing' if res.success else f'not flying: {self.phase}'
        if res.success:
            self.start_landing('/land')
        return res

    def estop_srv(self, _, res):
        self.start_landing('EMERGENCY STOP')     # works in every state
        res.success, res.message = True, 'LAND sent'
        return res

    # ---------------- main loop ----------------
    def loop(self):
        self.ready_pub.publish(Bool(data=self.phase == 'FLY'))
        self.setup_fcu()
        self.report()

        if self.phase in ('IDLE', 'LANDED', 'ABORTED'):
            return

        if self.phase == 'LANDING':
            if not self.fcu.armed:
                self.set_phase('LANDED')
            elif self.fcu.mode != 'LAND' and self.now() - self.last_request > 1.0:
                self.last_request = self.now()
                self.mode_cli.call_async(SetMode.Request(custom_mode='LAND'))
            return

        if self.phase == 'FLY':
            if self.now() - self.pose_time > 1.0:
                self.start_landing('position lost')
            else:
                self.fly()
            return

        # STARTING / CLIMB
        if self.now() - self.start_time > START_TIMEOUT:
            self.start_landing('start took too long')
            return
        if self.fcu.armed and self.fcu.mode == 'GUIDED' and self.pose.position.z > ALTITUDE - 0.2:
            self.set_phase('FLY')
            return
        if self.now() - self.last_request < 3.0:
            return
        self.last_request = self.now()

        # One request every 3 s, always for the first thing that is still missing
        if self.fcu.mode != 'GUIDED':
            if self.phase == 'CLIMB':
                self.set_phase('ABORTED')       # someone changed mode: hands off
                return
            self.mode_cli.call_async(SetMode.Request(custom_mode='GUIDED'))
        elif not self.fcu.armed:
            if self.phase == 'CLIMB':
                self.set_phase('ABORTED')
                return
            self.arm_cli.call_async(CommandBool.Request(value=True))
        elif self.phase != 'CLIMB':
            future = self.takeoff_cli.call_async(CommandTOL.Request(altitude=ALTITUDE))
            future.add_done_callback(self.takeoff_done)

    def takeoff_done(self, future):
        if self.phase != 'STARTING':
            return
        if future.result().success:
            self.set_phase('CLIMB')
        else:
            self.get_logger().warn('Take-off refused, retrying (see the MAVProxy console)')

    def fly(self):
        if not (self.fcu.armed and self.fcu.mode == 'GUIDED'):
            self.get_logger().warn('Disarmed or mode changed: giving up control')
            self.set_phase('ABORTED')
            return
        fresh = self.now() - self.cmd_time < CMD_TIMEOUT and self.now() - self.pose_time < 0.5
        fwd = clamp(self.cmd.linear.x, MAX_V) if fresh else 0.0
        left = clamp(self.cmd.linear.y, MAX_V) if fresh else 0.0
        q = self.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        out = Twist()
        out.linear.x = fwd * math.cos(yaw) - left * math.sin(yaw)
        out.linear.y = fwd * math.sin(yaw) + left * math.cos(yaw)
        out.linear.z = clamp(ALTITUDE - self.pose.position.z, 0.5)    # hold height
        out.angular.z = clamp(self.cmd.angular.z, MAX_W) if fresh else 0.0
        self.vel_pub.publish(out)

    def land(self):
        if self.phase in ('STARTING', 'CLIMB', 'FLY', 'LANDING') and self.fcu.armed:
            self.get_logger().info('Landing')
            future = self.mode_cli.call_async(SetMode.Request(custom_mode='LAND'))
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # keep ROS alive on Ctrl+C
    node = ArduControl()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.land()


if __name__ == '__main__':
    main()