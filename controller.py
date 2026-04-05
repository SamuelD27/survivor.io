"""
controller.py - Bluetooth HID Mouse Controller for Survivor.io Bot

Emulates a Bluetooth HID mouse using the Linux BlueZ stack. The GX10 registers
as a discoverable Bluetooth mouse that the iPhone pairs with via AssistiveTouch.

Architecture:
    - D-Bus / BlueZ: Adapter configuration (discoverable, device class, pairing)
    - ProfileManager1: Registers HID SDP record and receives L2CAP connections
    - HID reports: 3-byte mouse reports [buttons, dx, dy] sent over interrupt channel
    - Cursor tracker: Software-maintained (x, y) position with delta calculation

Pairing flow:
    1. Run this module to make the adapter discoverable
    2. On iPhone: Settings > Bluetooth > pair with GX10
    3. AssistiveTouch cursor appears on iPhone
    4. Bot can now send mouse events

Requires: bluez (system), dbus-python (pip)
Must run as root (or with appropriate Bluetooth capabilities).
"""

import logging
import os
import socket
import struct
import subprocess
import threading
import time

import dbus
import dbus.mainloop.glib
import dbus.service

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HID Report Descriptor: Standard 3-button relative mouse
# ---------------------------------------------------------------------------
HID_REPORT_DESCRIPTOR = bytes([
    0x05, 0x01,  # Usage Page (Generic Desktop Ctrls)
    0x09, 0x02,  # Usage (Mouse)
    0xA1, 0x01,  # Collection (Application)
    0x09, 0x01,  #   Usage (Pointer)
    0xA1, 0x00,  #   Collection (Physical)
    0x05, 0x09,  #     Usage Page (Button)
    0x19, 0x01,  #     Usage Minimum (Button 1 - Left)
    0x29, 0x03,  #     Usage Maximum (Button 3 - Middle)
    0x15, 0x00,  #     Logical Minimum (0)
    0x25, 0x01,  #     Logical Maximum (1)
    0x95, 0x03,  #     Report Count (3 buttons)
    0x75, 0x01,  #     Report Size (1 bit each)
    0x81, 0x02,  #     Input (Data, Variable, Absolute)
    0x95, 0x01,  #     Report Count (1)
    0x75, 0x05,  #     Report Size (5 bits padding)
    0x81, 0x01,  #     Input (Constant) - pad to full byte
    0x05, 0x01,  #     Usage Page (Generic Desktop Ctrls)
    0x09, 0x30,  #     Usage (X)
    0x09, 0x31,  #     Usage (Y)
    0x15, 0x81,  #     Logical Minimum (-127)
    0x25, 0x7F,  #     Logical Maximum (+127)
    0x75, 0x08,  #     Report Size (8 bits each)
    0x95, 0x02,  #     Report Count (2 axes)
    0x81, 0x06,  #     Input (Data, Variable, Relative)
    0xC0,        #   End Collection (Physical)
    0xC0,        # End Collection (Application)
])

# L2CAP Protocol/Service Multiplexer channels for HID
PSM_CONTROL = 0x11    # PSM 17: HID Control channel
PSM_INTERRUPT = 0x13  # PSM 19: HID Interrupt channel (reports go here)

# Bluetooth device class: Peripheral (mouse)
DEVICE_CLASS = 0x002580

# HIDP transaction types (upper nibble of header byte)
HIDP_HANDSHAKE     = 0x00
HIDP_HID_CONTROL   = 0x10
HIDP_GET_REPORT    = 0x40
HIDP_SET_REPORT    = 0x50
HIDP_GET_PROTOCOL  = 0x60
HIDP_SET_PROTOCOL  = 0x70
HIDP_GET_IDLE      = 0x80
HIDP_SET_IDLE      = 0x90
HIDP_DATA          = 0xA0

# HIDP handshake result codes
HIDP_HSHK_SUCCESSFUL = 0x00
HIDP_HSHK_ERR_UNKNOWN = 0x0E

# SDP record template for the HID service
SDP_RECORD_XML = """<?xml version="1.0" encoding="UTF-8" ?>
<record>
  <attribute id="0x0001"> <!-- ServiceClassIDList -->
    <sequence>
      <uuid value="0x1124" /> <!-- HID -->
    </sequence>
  </attribute>
  <attribute id="0x0004"> <!-- ProtocolDescriptorList -->
    <sequence>
      <sequence>
        <uuid value="0x0100" /> <!-- L2CAP -->
        <uint16 value="0x0011" /> <!-- PSM: HID Control -->
      </sequence>
      <sequence>
        <uuid value="0x0011" /> <!-- HIDP -->
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x0005"> <!-- BrowseGroupList -->
    <sequence>
      <uuid value="0x1002" /> <!-- PublicBrowseRoot -->
    </sequence>
  </attribute>
  <attribute id="0x0006"> <!-- LanguageBaseAttributeIDList -->
    <sequence>
      <uint16 value="0x656E" /> <!-- en -->
      <uint16 value="0x006A" /> <!-- UTF-8 -->
      <uint16 value="0x0100" /> <!-- PrimaryLanguage -->
    </sequence>
  </attribute>
  <attribute id="0x0009"> <!-- ProfileDescriptorList -->
    <sequence>
      <sequence>
        <uuid value="0x1124" /> <!-- HID -->
        <uint16 value="0x0101" /> <!-- Version 1.1 -->
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x000D"> <!-- AdditionalProtocolDescriptorLists -->
    <sequence>
      <sequence>
        <sequence>
          <uuid value="0x0100" /> <!-- L2CAP -->
          <uint16 value="0x0013" /> <!-- PSM: HID Interrupt -->
        </sequence>
        <sequence>
          <uuid value="0x0011" /> <!-- HIDP -->
        </sequence>
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x0100"> <!-- ServiceName -->
    <text value="Survivor Bot Mouse" />
  </attribute>
  <attribute id="0x0101"> <!-- ServiceDescription -->
    <text value="Bluetooth HID Mouse for Survivor.io Bot" />
  </attribute>
  <attribute id="0x0102"> <!-- ProviderName -->
    <text value="SurvivorBot" />
  </attribute>
  <attribute id="0x0200"> <!-- HIDDeviceReleaseNumber -->
    <uint16 value="0x0100" />
  </attribute>
  <attribute id="0x0201"> <!-- HIDParserVersion -->
    <uint16 value="0x0111" />
  </attribute>
  <attribute id="0x0202"> <!-- HIDDeviceSubclass: Mouse -->
    <uint8 value="0x80" />
  </attribute>
  <attribute id="0x0203"> <!-- HIDCountryCode -->
    <uint8 value="0x00" />
  </attribute>
  <attribute id="0x0204"> <!-- HIDVirtualCable -->
    <boolean value="true" />
  </attribute>
  <attribute id="0x0205"> <!-- HIDReconnectInitiate -->
    <boolean value="true" />
  </attribute>
  <attribute id="0x0206"> <!-- HIDDescriptorList -->
    <sequence>
      <sequence>
        <uint8 value="0x22" /> <!-- Report Descriptor type -->
        <text encoding="hex" value="{report_descriptor_hex}" />
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x0207"> <!-- HIDLANGIDBaseList -->
    <sequence>
      <sequence>
        <uint16 value="0x0409" /> <!-- English (US) -->
        <uint16 value="0x0100" />
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x020B"> <!-- HIDProfileVersion -->
    <uint16 value="0x0100" />
  </attribute>
  <attribute id="0x020C"> <!-- HIDSupervisionTimeout -->
    <uint16 value="0x0C80" />
  </attribute>
  <attribute id="0x020D"> <!-- HIDNormallyConnectable -->
    <boolean value="true" />
  </attribute>
  <attribute id="0x020E"> <!-- HIDBootDevice -->
    <boolean value="true" />
  </attribute>
</record>
"""


# ---------------------------------------------------------------------------
# BlueZ D-Bus Pairing Agent
# ---------------------------------------------------------------------------

AGENT_PATH = "/com/survivorbot/agent"


class PairingAgent(dbus.service.Object):
    """Minimal BlueZ pairing agent that auto-accepts all pairing requests."""

    @dbus.service.method("org.bluez.Agent1", in_signature="", out_signature="")
    def Release(self):
        logger.info("Agent: released")

    @dbus.service.method("org.bluez.Agent1", in_signature="os", out_signature="")
    def AuthorizeService(self, device, uuid):
        logger.info("Agent: authorizing service %s for %s", uuid, device)

    @dbus.service.method("org.bluez.Agent1", in_signature="o", out_signature="s")
    def RequestPinCode(self, device):
        logger.info("Agent: PIN requested by %s, returning '0000'", device)
        return "0000"

    @dbus.service.method("org.bluez.Agent1", in_signature="o", out_signature="u")
    def RequestPasskey(self, device):
        logger.info("Agent: passkey requested by %s, returning 0", device)
        return dbus.UInt32(0)

    @dbus.service.method("org.bluez.Agent1", in_signature="ou", out_signature="")
    def DisplayPasskey(self, device, passkey):
        logger.info("Agent: display passkey %06d for %s", passkey, device)

    @dbus.service.method("org.bluez.Agent1", in_signature="os", out_signature="")
    def DisplayPinCode(self, device, pincode):
        logger.info("Agent: display PIN %s for %s", pincode, device)

    @dbus.service.method("org.bluez.Agent1", in_signature="ou", out_signature="")
    def RequestConfirmation(self, device, passkey):
        logger.info("Agent: confirming passkey %06d for %s", passkey, device)

    @dbus.service.method("org.bluez.Agent1", in_signature="o", out_signature="")
    def RequestAuthorization(self, device):
        logger.info("Agent: authorizing device %s", device)

    @dbus.service.method("org.bluez.Agent1", in_signature="", out_signature="")
    def Cancel(self):
        logger.info("Agent: pairing cancelled")


# ---------------------------------------------------------------------------
# HID Profile (receives L2CAP connections from BlueZ)
# ---------------------------------------------------------------------------

PROFILE_PATH = "/com/survivorbot/hidprofile"


class HIDProfile(dbus.service.Object):
    """
    BlueZ Profile1 implementation that receives HID L2CAP connections.

    When the iPhone connects, BlueZ calls NewConnection with a file descriptor
    for the L2CAP channel. We wrap it in a socket for sending HID reports.
    """

    def __init__(self, bus, path, controller):
        super().__init__(bus, path)
        self.controller = controller

    @dbus.service.method("org.bluez.Profile1", in_signature="oha{sv}", out_signature="")
    def NewConnection(self, device, fd, properties):
        fd = fd.take()  # Take ownership of the file descriptor
        sock = socket.fromfd(fd, socket.AF_BLUETOOTH, socket.SOCK_SEQPACKET)
        os.close(fd)  # fromfd() dups the fd, close the original

        logger.info("Profile: NewConnection from %s (fd=%d)", device, sock.fileno())

        # Determine which channel this is based on connection order.
        # BlueZ delivers control channel first, then interrupt.
        if self.controller._control_client is None:
            self.controller._control_client = sock
            logger.info("Profile: Control channel established")
        elif self.controller._interrupt_client is None:
            self.controller._interrupt_client = sock
            self.controller.connected = True
            logger.info("Profile: Interrupt channel established -- HID ready")
        else:
            logger.warning("Profile: Extra connection received, closing")
            sock.close()

    @dbus.service.method("org.bluez.Profile1", in_signature="o", out_signature="")
    def RequestDisconnection(self, device):
        logger.info("Profile: Disconnection requested by %s", device)
        self.controller.connected = False
        self.controller._control_client = None
        self.controller._interrupt_client = None

    @dbus.service.method("org.bluez.Profile1", in_signature="", out_signature="")
    def Release(self):
        logger.info("Profile: Released")


# ---------------------------------------------------------------------------
# Bluetooth HID Mouse Controller
# ---------------------------------------------------------------------------

class BluetoothMouseController:
    """
    Emulates a Bluetooth HID mouse via BlueZ.

    Uses ProfileManager1 to register HID SDP record and receive L2CAP
    connections via D-Bus callbacks (no raw socket conflicts).
    """

    def __init__(self, adapter_path="/org/bluez/hci0", screen_width=1920,
                 screen_height=1080):
        self.adapter_path = adapter_path
        self.screen_width = screen_width
        self.screen_height = screen_height

        # Coordinate scaling: frame pixels -> iOS cursor units (screen points).
        # iPhone 15 screen is 393x852 points. AirPlay frame is 498x1080.
        # Default 1.0 means frame pixels == cursor units (overridden after calibration).
        self.scale_x = 1.0
        self.scale_y = 1.0

        # Software-tracked cursor position in CURSOR UNITS (iOS points).
        # After corner_reset(), this is (0, 0).
        self.cursor_x = 0
        self.cursor_y = 0
        self._cursor_synced = False  # True after corner_reset()

        # L2CAP sockets and connections
        self._control_socket = None
        self._interrupt_socket = None
        self._control_client = None
        self._interrupt_client = None

        # D-Bus objects
        self._bus = None
        self._agent = None
        self._profile = None
        self._mainloop = None
        self._mainloop_thread = None

        # Connection state
        self.connected = False
        self._control_reader_thread = None
        self._protocol_mode = 0  # 0 = Boot Protocol, 1 = Report Protocol

    # -------------------------------------------------------------------
    # D-Bus / BlueZ Adapter Setup
    # -------------------------------------------------------------------

    def configure_adapter(self):
        """Configure the BlueZ adapter for HID mouse emulation."""
        logger.info("Configuring BlueZ adapter at %s", self.adapter_path)

        dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
        self._bus = dbus.SystemBus()

        adapter_obj = self._bus.get_object("org.bluez", self.adapter_path)
        adapter_props = dbus.Interface(
            adapter_obj, "org.freedesktop.DBus.Properties"
        )

        adapter_props.Set("org.bluez.Adapter1", "Powered", dbus.Boolean(True))
        adapter_props.Set("org.bluez.Adapter1", "Discoverable", dbus.Boolean(True))
        adapter_props.Set("org.bluez.Adapter1", "DiscoverableTimeout", dbus.UInt32(0))
        adapter_props.Set("org.bluez.Adapter1", "Pairable", dbus.Boolean(True))
        adapter_props.Set("org.bluez.Adapter1", "PairableTimeout", dbus.UInt32(0))

        # Set device class to Peripheral/Mouse via hciconfig
        try:
            subprocess.run(
                ["hciconfig", "hci0", "class", "0x%06X" % DEVICE_CLASS],
                check=True, capture_output=True, text=True,
            )
            logger.info("Device class set to 0x%06X via hciconfig", DEVICE_CLASS)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.warning("Could not set device class: %s", e)

        logger.info("Adapter configured: discoverable, pairable")

        # Register pairing agent
        self._register_agent()

    def _register_agent(self):
        """Register the NoInputNoOutput pairing agent with BlueZ."""
        self._agent = PairingAgent(self._bus, AGENT_PATH)

        agent_manager = dbus.Interface(
            self._bus.get_object("org.bluez", "/org/bluez"),
            "org.bluez.AgentManager1",
        )

        agent_manager.RegisterAgent(AGENT_PATH, "NoInputNoOutput")
        agent_manager.RequestDefaultAgent(AGENT_PATH)

        logger.info("Pairing agent registered at %s (NoInputNoOutput)", AGENT_PATH)

    # -------------------------------------------------------------------
    # HID Profile Registration
    # -------------------------------------------------------------------

    def register_hid_profile(self):
        """Register HID profile via ProfileManager1 with full SDP record."""
        descriptor_hex = HID_REPORT_DESCRIPTOR.hex()
        sdp_xml = SDP_RECORD_XML.replace("{report_descriptor_hex}", descriptor_hex)

        self._profile = HIDProfile(self._bus, PROFILE_PATH, self)

        profile_manager = dbus.Interface(
            self._bus.get_object("org.bluez", "/org/bluez"),
            "org.bluez.ProfileManager1",
        )

        HID_UUID = "00001124-0000-1000-8000-00805f9b34fb"

        try:
            profile_manager.RegisterProfile(PROFILE_PATH, HID_UUID, {
                "Role": dbus.String("server"),
                "RequireAuthentication": dbus.Boolean(False),
                "RequireAuthorization": dbus.Boolean(False),
                "ServiceRecord": dbus.String(sdp_xml),
            })
            logger.info("HID profile registered with SDP record")
        except dbus.exceptions.DBusException as e:
            if "AlreadyExists" in str(e) or "already registered" in str(e).lower():
                logger.info("HID profile already registered")
            else:
                raise

    def _start_mainloop(self):
        """Start GLib main loop in a daemon thread for D-Bus callbacks."""
        from gi.repository import GLib
        self._mainloop = GLib.MainLoop()

        def run():
            logger.debug("GLib main loop started")
            self._mainloop.run()
            logger.debug("GLib main loop stopped")

        self._mainloop_thread = threading.Thread(target=run, daemon=True)
        self._mainloop_thread.start()

    # -------------------------------------------------------------------
    # HIDP Control Channel Handler
    # -------------------------------------------------------------------

    def _start_control_reader(self):
        """Start a daemon thread to read and respond to HIDP commands on PSM 17."""
        def _reader():
            logger.debug("Control channel reader started")
            while self.connected and self._control_client:
                try:
                    data = self._control_client.recv(64)
                    if not data:
                        logger.warning("Control channel closed by peer")
                        break
                    self._handle_control_message(data)
                except (ConnectionResetError, BrokenPipeError, OSError) as e:
                    if self.connected:
                        logger.warning("Control channel read error: %s", e)
                    break
            logger.debug("Control channel reader stopped")

        self._control_reader_thread = threading.Thread(target=_reader, daemon=True)
        self._control_reader_thread.start()

    def _handle_control_message(self, data):
        """Parse and respond to a HIDP control channel message."""
        if len(data) < 1:
            return

        header = data[0]
        trans_type = header & 0xF0
        param = header & 0x0F

        logger.debug("Control channel recv: header=0x%02X trans=0x%02X param=0x%X data=%s",
                      header, trans_type, param, data.hex())

        try:
            if trans_type == HIDP_SET_PROTOCOL:
                # param: 0 = Boot Protocol, 1 = Report Protocol
                self._protocol_mode = param
                logger.info("HIDP: SET_PROTOCOL(%s)",
                            "Boot" if param == 0 else "Report")
                self._control_client.send(bytes([HIDP_HANDSHAKE | HIDP_HSHK_SUCCESSFUL]))

            elif trans_type == HIDP_GET_PROTOCOL:
                logger.info("HIDP: GET_PROTOCOL -> %d", self._protocol_mode)
                self._control_client.send(bytes([HIDP_DATA | 0x00, self._protocol_mode]))

            elif trans_type == HIDP_SET_IDLE:
                logger.info("HIDP: SET_IDLE")
                self._control_client.send(bytes([HIDP_HANDSHAKE | HIDP_HSHK_SUCCESSFUL]))

            elif trans_type == HIDP_GET_IDLE:
                logger.info("HIDP: GET_IDLE -> 0")
                self._control_client.send(bytes([HIDP_DATA | 0x00, 0x00]))

            elif trans_type == HIDP_GET_REPORT:
                # Respond with a zero-state input report
                report_type = param & 0x03
                logger.info("HIDP: GET_REPORT(type=%d)", report_type)
                # Input report: buttons=0, dx=0, dy=0
                self._control_client.send(bytes([HIDP_DATA | report_type, 0x00, 0x00, 0x00]))

            elif trans_type == HIDP_SET_REPORT:
                logger.info("HIDP: SET_REPORT")
                self._control_client.send(bytes([HIDP_HANDSHAKE | HIDP_HSHK_SUCCESSFUL]))

            elif trans_type == HIDP_HID_CONTROL:
                logger.info("HIDP: HID_CONTROL(param=0x%X)", param)
                # 0 = NOP, 1 = Hard Reset, 2 = Soft Reset, 3 = Suspend, 4 = Exit Suspend

            else:
                logger.debug("HIDP: Unhandled transaction 0x%02X", header)
                self._control_client.send(bytes([HIDP_HANDSHAKE | HIDP_HSHK_SUCCESSFUL]))

        except (ConnectionResetError, BrokenPipeError, OSError) as e:
            logger.warning("Control channel send error: %s", e)

    # -------------------------------------------------------------------
    # HID Report Sending
    # -------------------------------------------------------------------

    def _send_report(self, buttons, dx, dy):
        """Send a 3-byte HID mouse report over the interrupt channel."""
        dx = max(-127, min(127, dx))
        dy = max(-127, min(127, dy))

        report = struct.pack("BBbb", 0xA1, buttons, dx, dy)

        if self._interrupt_client:
            try:
                self._interrupt_client.send(report)
            except (ConnectionResetError, BrokenPipeError, OSError) as e:
                logger.error("BT connection lost: %s", e)
                self.connected = False
                self._interrupt_client = None
                self._control_client = None
        else:
            logger.debug("Send report (not connected): buttons=%d dx=%d dy=%d",
                         buttons, dx, dy)

        self.cursor_x += dx
        self.cursor_y += dy

    def _move_to(self, target_x, target_y, step_size=15, step_delay=0.03):
        """
        Move the cursor to an absolute target via chunked relative reports.

        Uses moderate step sizes (default 15) to stay in iOS's low-acceleration
        zone (~1.0-1.1x) while keeping movement fast.
        """
        total_dx = target_x - self.cursor_x
        total_dy = target_y - self.cursor_y

        logger.debug(
            "Moving cursor from (%d, %d) to (%d, %d), delta=(%d, %d)",
            self.cursor_x, self.cursor_y, target_x, target_y,
            total_dx, total_dy,
        )

        while total_dx != 0 or total_dy != 0:
            step_dx = max(-step_size, min(step_size, total_dx))
            step_dy = max(-step_size, min(step_size, total_dy))

            self._send_report(0x00, step_dx, step_dy)

            total_dx -= step_dx
            total_dy -= step_dy

            if step_delay > 0:
                time.sleep(step_delay)

    def corner_reset(self):
        """
        Drive the cursor to the top-left corner (0, 0) by flooding with
        max-negative deltas. This establishes a known cursor position
        since we can't read the real AssistiveTouch cursor location.

        Sends movement-only reports (no button) to avoid any stray
        click/drag events that could interfere with subsequent actions.
        """
        logger.info("Corner reset: driving cursor to (0, 0)")

        # Send enough max-negative reports to cover any screen size.
        # No button held -- avoids stray click at (0,0) on release,
        # and avoids drag interpretation that confuses iOS click state.
        for _ in range(20):
            self._send_report(0x00, -127, -127)
            time.sleep(0.003)

        # Final idle report to confirm pointer stopped
        time.sleep(0.02)
        self._send_report(0x00, 0, 0)
        time.sleep(0.05)

        self.cursor_x = 0
        self.cursor_y = 0
        self._cursor_synced = True
        logger.info("Corner reset complete, cursor at (0, 0)")

    # -------------------------------------------------------------------
    # Public Input Methods
    # -------------------------------------------------------------------

    def calibrate(self, frame_w, frame_h, screen_points_w=393, screen_points_h=852,
                  tracking_factor_x=2.89, tracking_factor_y=2.31):
        """
        Set coordinate scaling from frame pixels to HID delta units.

        Incorporates iOS AssistiveTouch tracking speed compensation.
        The tracking factors were measured empirically: iOS multiplies each
        HID delta by this factor, so we divide to compensate.

        Args:
            frame_w, frame_h: AirPlay frame dimensions in pixels.
            screen_points_w, screen_points_h: iPhone screen in UIKit points.
                iPhone 15 default: 393x852.
            tracking_factor_x, tracking_factor_y: iOS tracking speed multipliers.
                Measured at below-medium tracking speed (2026-03-21).
        """
        self.scale_x = screen_points_w / frame_w / tracking_factor_x
        self.scale_y = screen_points_h / frame_h / tracking_factor_y
        logger.info(
            "Calibrated: frame %dx%d -> screen %dx%d points, "
            "tracking=(%.2f, %.2f), effective_scale=(%.4f, %.4f)",
            frame_w, frame_h, screen_points_w, screen_points_h,
            tracking_factor_x, tracking_factor_y,
            self.scale_x, self.scale_y,
        )

    def _to_cursor_coords(self, frame_x, frame_y):
        """Convert frame pixel coordinates to cursor (iOS point) coordinates."""
        return int(frame_x * self.scale_x), int(frame_y * self.scale_y)

    def click(self, x, y, button=0x01):
        """Move the cursor to (x, y) in frame coords and perform a click.

        Uses the iOS idle-settle-click protocol:
        1. Move to target
        2. Send idle reports (no movement, no buttons) to signal pointer stopped
        3. Settle pause so iOS transitions pointer to 'stationary' state
        4. Press button
        5. Hold (no reports) so iOS tap recognizer sees no movement
        6. Release button
        """
        cx, cy = self._to_cursor_coords(x, y)
        logger.info("Click at frame=(%d, %d) cursor=(%d, %d), button=0x%02X",
                     x, y, cx, cy, button)

        # Corner reset to establish known cursor position
        self.corner_reset()
        self._move_to(cx, cy)

        # Idle reports: explicitly signal pointer has stopped moving
        time.sleep(0.05)
        self._send_report(0x00, 0, 0)
        time.sleep(0.05)
        self._send_report(0x00, 0, 0)

        # Settle: let iOS register pointer as stationary
        time.sleep(0.1)

        # Press (no movement delta)
        self._send_report(button, 0, 0)
        # Hold -- send nothing so tap recognizer sees zero movement
        time.sleep(0.2)
        # Release
        self._send_report(0x00, 0, 0)

    def drag(self, x1, y1, x2, y2, duration=0.5):
        """Drag from (x1, y1) to (x2, y2) in frame coords with left button held."""
        cx1, cy1 = self._to_cursor_coords(x1, y1)
        cx2, cy2 = self._to_cursor_coords(x2, y2)
        logger.info("Drag from frame=(%d,%d) to (%d,%d), cursor=(%d,%d)->(%d,%d)",
                     x1, y1, x2, y2, cx1, cy1, cx2, cy2)

        self.corner_reset()

        self._move_to(cx1, cy1)
        self._send_report(0x01, 0, 0)
        time.sleep(0.05)

        total_dx = cx2 - cx1
        total_dy = cy2 - cy1
        step_size = 8
        max_steps = max(abs(total_dx), abs(total_dy), 1) / step_size + 1
        step_delay = duration / max(max_steps, 1)

        remaining_dx = total_dx
        remaining_dy = total_dy

        while remaining_dx != 0 or remaining_dy != 0:
            step_dx = max(-step_size, min(step_size, remaining_dx))
            step_dy = max(-step_size, min(step_size, remaining_dy))

            self._send_report(0x01, step_dx, step_dy)

            remaining_dx -= step_dx
            remaining_dy -= step_dy

            if step_delay > 0:
                time.sleep(step_delay)

        time.sleep(0.05)
        self._send_report(0x00, 0, 0)

    def joystick_start(self, direction_dx, direction_dy, joystick_x=None,
                       joystick_y=None):
        """Begin a virtual joystick hold in the given direction (frame coords)."""
        jx = joystick_x if joystick_x is not None else self.screen_width // 2
        jy = joystick_y if joystick_y is not None else self.screen_height // 2

        cx, cy = self._to_cursor_coords(jx, jy)
        # Scale direction vector too
        sdx = int(direction_dx * self.scale_x)
        sdy = int(direction_dy * self.scale_y)

        logger.info(
            "Joystick start at frame=(%d, %d) cursor=(%d, %d), dir=(%d, %d)",
            jx, jy, cx, cy, sdx, sdy,
        )

        self.corner_reset()
        self._move_to(cx, cy)
        self._send_report(0x01, 0, 0)
        time.sleep(0.02)
        self._send_report(0x01, max(-127, min(127, sdx)),
                          max(-127, min(127, sdy)))

    def joystick_update(self, direction_dx, direction_dy):
        """Update the joystick direction while the button is held."""
        self._send_report(0x01, max(-127, min(127, direction_dx)),
                          max(-127, min(127, direction_dy)))

    def joystick_stop(self):
        """Release the virtual joystick."""
        logger.info("Joystick stop")
        self._send_report(0x00, 0, 0)

    def circle_move(self, joystick_frame_x, joystick_frame_y,
                    loops=3, radius=10, hold_time=0.2):
        """
        Move the character in a wide pattern via the virtual joystick.

        Uses the floating joystick: press anywhere on the left side of
        screen, then drag. Each direction is a separate press-drag-release
        cycle to prevent cumulative drift from iOS acceleration asymmetry.
        """
        jx, jy = self._to_cursor_coords(joystick_frame_x, joystick_frame_y)
        logger.info("Circle move: joystick frame=(%d,%d) cursor=(%d,%d) loops=%d",
                    joystick_frame_x, joystick_frame_y, jx, jy, loops)

        # 8 directions for wide coverage of the arena
        r = radius
        d = int(r * 0.707)
        directions = [
            (r, 0), (d, d), (0, r), (-d, d),
            (-r, 0), (-d, -d), (0, -r), (d, -d),
        ]

        for _ in range(loops):
            for dx, dy in directions:
                # Fresh press-drag-release for each direction.
                # This prevents drift because each cycle starts from
                # the floating joystick's auto-centered position.
                self.corner_reset()
                self._move_to(jx, jy)

                # Idle + settle before press (same as click protocol)
                time.sleep(0.05)
                self._send_report(0x00, 0, 0)
                time.sleep(0.05)

                # Press, drag in direction, hold
                self._send_report(0x01, 0, 0)
                time.sleep(0.02)
                self._send_report(0x01, dx, dy)
                time.sleep(hold_time)

                # Release -- joystick auto-centers
                self._send_report(0x00, 0, 0)
                time.sleep(0.05)

    # -------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------

    def _open_l2cap_sockets(self):
        """Open raw L2CAP server sockets on PSM 17 (control) and PSM 19 (interrupt)."""
        logger.info("Opening L2CAP listeners on PSM %d and %d",
                     PSM_CONTROL, PSM_INTERRUPT)

        self._control_socket = socket.socket(
            socket.AF_BLUETOOTH, socket.SOCK_SEQPACKET, socket.BTPROTO_L2CAP
        )
        self._control_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._control_socket.bind((socket.BDADDR_ANY, PSM_CONTROL))
        self._control_socket.listen(1)

        self._interrupt_socket = socket.socket(
            socket.AF_BLUETOOTH, socket.SOCK_SEQPACKET, socket.BTPROTO_L2CAP
        )
        self._interrupt_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._interrupt_socket.bind((socket.BDADDR_ANY, PSM_INTERRUPT))
        self._interrupt_socket.listen(1)

        logger.info("L2CAP listeners ready")

    def setup(self):
        """Full setup: sockets first, then adapter config and HID profile."""
        # Bind L2CAP sockets BEFORE registering profile so BlueZ doesn't
        # try to claim these PSMs. ProfileManager1 is only for SDP record.
        self._open_l2cap_sockets()
        self.configure_adapter()
        self.register_hid_profile()
        self._start_mainloop()

    def wait_for_connection(self, timeout=120):
        """Block until the iPhone connects on both HID channels."""
        logger.info("Waiting for iPhone HID connection (timeout=%ds)...", timeout)
        logger.info("On iPhone: Settings > Bluetooth > tap 'gx10-380b'")

        self._control_socket.settimeout(timeout)
        self._interrupt_socket.settimeout(timeout)

        try:
            logger.info("Waiting for control channel (PSM %d)...", PSM_CONTROL)
            self._control_client, control_addr = self._control_socket.accept()
            logger.info("Control channel connected from %s", control_addr[0])

            logger.info("Waiting for interrupt channel (PSM %d)...", PSM_INTERRUPT)
            self._interrupt_client, interrupt_addr = self._interrupt_socket.accept()
            logger.info("Interrupt channel connected from %s", interrupt_addr[0])
        except socket.timeout:
            raise RuntimeError(
                f"No HID connection within {timeout}s. "
                "Make sure iPhone is paired and AssistiveTouch is enabled."
            )

        self.connected = True
        logger.info("HID connection established -- ready to send mouse reports")

        # Start control channel reader to handle HIDP commands from host
        self._start_control_reader()

        # Give iOS time to send SET_PROTOCOL and other init commands
        time.sleep(1.0)

        # Send a zero-movement warmup report to confirm the channel works
        logger.info("Sending warmup report...")
        self._send_report(0x00, 0, 0)
        time.sleep(0.2)

    def shutdown(self):
        """Clean up all resources."""
        logger.info("Shutting down Bluetooth controller")

        for sock in (self._control_client, self._interrupt_client,
                     self._control_socket, self._interrupt_socket):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

        self._control_client = None
        self._interrupt_client = None
        self._control_socket = None
        self._interrupt_socket = None
        self.connected = False

        if self._mainloop:
            self._mainloop.quit()

        logger.info("Bluetooth controller shut down")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("--- Bluetooth HID Mouse Controller Test ---")
    logger.info("This must be run as root (sudo).")
    logger.info("")

    controller = BluetoothMouseController()

    # Test cursor tracking without actual Bluetooth connection
    logger.info("--- Testing cursor tracker (no BT connection needed) ---")
    logger.info("Initial cursor: (%d, %d)", controller.cursor_x, controller.cursor_y)

    controller.click(500, 300)
    logger.info("After click(500, 300): cursor=(%d, %d)",
                controller.cursor_x, controller.cursor_y)

    controller.joystick_start(50, -30)
    logger.info("After joystick_start(50, -30): cursor=(%d, %d)",
                controller.cursor_x, controller.cursor_y)
    controller.joystick_stop()

    logger.info("")
    logger.info("--- To test with real BT, run: sudo python3 controller.py ---")
    logger.info("Then pair from iPhone: Settings > Bluetooth > look for GX10")
