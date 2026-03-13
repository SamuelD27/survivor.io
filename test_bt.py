#!/usr/bin/env python3
"""Quick test: register HID profile with SDP record and set mouse device class."""
import subprocess
import dbus
import dbus.mainloop.glib

# HID Report Descriptor (3-button relative mouse)
HID_REPORT_DESCRIPTOR = bytes([
    0x05, 0x01, 0x09, 0x02, 0xA1, 0x01, 0x09, 0x01,
    0xA1, 0x00, 0x05, 0x09, 0x19, 0x01, 0x29, 0x03,
    0x15, 0x00, 0x25, 0x01, 0x95, 0x03, 0x75, 0x01,
    0x81, 0x02, 0x95, 0x01, 0x75, 0x05, 0x81, 0x01,
    0x05, 0x01, 0x09, 0x30, 0x09, 0x31, 0x15, 0x81,
    0x25, 0x7F, 0x75, 0x08, 0x95, 0x02, 0x81, 0x06,
    0xC0, 0xC0,
])

SDP_RECORD_XML = """<?xml version="1.0" encoding="UTF-8" ?>
<record>
  <attribute id="0x0001">
    <sequence>
      <uuid value="0x1124" />
    </sequence>
  </attribute>
  <attribute id="0x0004">
    <sequence>
      <sequence>
        <uuid value="0x0100" />
        <uint16 value="0x0011" />
      </sequence>
      <sequence>
        <uuid value="0x0011" />
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x0005">
    <sequence>
      <uuid value="0x1002" />
    </sequence>
  </attribute>
  <attribute id="0x0006">
    <sequence>
      <uint16 value="0x656E" />
      <uint16 value="0x006A" />
      <uint16 value="0x0100" />
    </sequence>
  </attribute>
  <attribute id="0x0009">
    <sequence>
      <sequence>
        <uuid value="0x1124" />
        <uint16 value="0x0101" />
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x000D">
    <sequence>
      <sequence>
        <sequence>
          <uuid value="0x0100" />
          <uint16 value="0x0013" />
        </sequence>
        <sequence>
          <uuid value="0x0011" />
        </sequence>
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x0100">
    <text value="Survivor Bot Mouse" />
  </attribute>
  <attribute id="0x0101">
    <text value="Bluetooth HID Mouse" />
  </attribute>
  <attribute id="0x0200">
    <uint16 value="0x0100" />
  </attribute>
  <attribute id="0x0201">
    <uint16 value="0x0111" />
  </attribute>
  <attribute id="0x0202">
    <uint8 value="0x80" />
  </attribute>
  <attribute id="0x0203">
    <uint8 value="0x00" />
  </attribute>
  <attribute id="0x0204">
    <boolean value="true" />
  </attribute>
  <attribute id="0x0205">
    <boolean value="true" />
  </attribute>
  <attribute id="0x0206">
    <sequence>
      <sequence>
        <uint8 value="0x22" />
        <text encoding="hex" value="{descriptor_hex}" />
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x0207">
    <sequence>
      <sequence>
        <uint16 value="0x0409" />
        <uint16 value="0x0100" />
      </sequence>
    </sequence>
  </attribute>
  <attribute id="0x020B">
    <uint16 value="0x0100" />
  </attribute>
  <attribute id="0x020C">
    <uint16 value="0x0C80" />
  </attribute>
  <attribute id="0x020D">
    <boolean value="true" />
  </attribute>
  <attribute id="0x020E">
    <boolean value="true" />
  </attribute>
</record>
"""

# -- Step 1: Set device class to Peripheral/Mouse via hciconfig --
print("Setting device class to 0x002580 (Peripheral/Mouse)...")
subprocess.run(["hciconfig", "hci0", "class", "0x002580"], check=True)
result = subprocess.run(["hciconfig", "hci0", "class"], capture_output=True, text=True)
print(result.stdout.strip())

# -- Step 2: Configure adapter via D-Bus --
dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
bus = dbus.SystemBus()

adapter = bus.get_object("org.bluez", "/org/bluez/hci0")
props = dbus.Interface(adapter, "org.freedesktop.DBus.Properties")
props.Set("org.bluez.Adapter1", "Powered", dbus.Boolean(True))
props.Set("org.bluez.Adapter1", "Discoverable", dbus.Boolean(True))
props.Set("org.bluez.Adapter1", "DiscoverableTimeout", dbus.UInt32(0))
props.Set("org.bluez.Adapter1", "Pairable", dbus.Boolean(True))
props.Set("org.bluez.Adapter1", "PairableTimeout", dbus.UInt32(0))
print("Adapter: discoverable=yes, pairable=yes")

# -- Step 3: Unregister stale profile, then register with full SDP record --
pm = dbus.Interface(
    bus.get_object("org.bluez", "/org/bluez"),
    "org.bluez.ProfileManager1",
)

# Try to unregister any previously registered profile
for path in ["/com/test/hid", "/com/survivorbot/hidprofile"]:
    try:
        pm.UnregisterProfile(path)
        print(f"Unregistered stale profile at {path}")
    except dbus.exceptions.DBusException:
        pass

# Build SDP XML with the actual HID report descriptor
sdp_xml = SDP_RECORD_XML.replace("{descriptor_hex}", HID_REPORT_DESCRIPTOR.hex())

HID_UUID = "00001124-0000-1000-8000-00805f9b34fb"
PROFILE_PATH = "/com/survivorbot/hidprofile"

pm.RegisterProfile(PROFILE_PATH, HID_UUID, {
    "Role": dbus.String("server"),
    "RequireAuthentication": dbus.Boolean(False),
    "RequireAuthorization": dbus.Boolean(False),
    "ServiceRecord": dbus.String(sdp_xml),
})
print(f"HID profile registered at {PROFILE_PATH} with SDP record")
print()
print("Device should now appear as a mouse on iPhone.")
print("Go to: Settings > Bluetooth > tap 'gx10-380b'")
