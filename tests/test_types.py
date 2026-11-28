import unittest

from gauge.core.types import ANALOG, DIGITAL, MERCURY, ChannelReading, DialReading


class ReadingTypeTests(unittest.TestCase):
    def test_reading_method_vocabulary_is_separate_from_instrument_class(self):
        self.assertEqual(ANALOG, "analog_pointer")
        self.assertEqual(DIGITAL, "digital_display")
        self.assertEqual(MERCURY, "liquid_column")

    def test_primary_channel_updates_legacy_value_and_unit(self):
        reading = DialReading(gauge_type=ANALOG)
        reading.add_channel(ChannelReading(
            channel_id="pressure_bar", quantity="pressure", value=5.0, unit="bar",
            scale_id="scale_secondary", indicator_id="pointer_0", is_primary=False,
        ))
        reading.add_channel(ChannelReading(
            channel_id="pressure_mpa", quantity="pressure", value=0.5, unit="MPa",
            scale_id="scale_primary", indicator_id="pointer_0", is_primary=True,
        ))
        self.assertEqual(reading.value, 0.5)
        self.assertEqual(reading.unit, "MPa")
        self.assertEqual(len(reading.channels), 2)
        self.assertTrue(reading.ok)


if __name__ == "__main__":
    unittest.main()
