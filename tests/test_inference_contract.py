import json
import unittest

from gauge.core.types import ChannelReading, DialReading
from tools.net.inference import reading_row


class InferenceContractTests(unittest.TestCase):
    def test_rows_include_channels_and_independent_confidence(self):
        reading = DialReading(value=0.5, unit="MPa", gauge_type="analog_pointer",
                              unit_conf=0.61, range_conf=None)
        reading.add_channel(ChannelReading(
            channel_id="pressure_mpa", quantity="pressure", value=0.5, unit="MPa",
            scale_id="scale_primary", indicator_id="pointer_0", is_primary=True, conf=0.9,
        ))
        row = reading_row("sample.jpg", 0, reading)
        self.assertEqual(row["unit_conf"], 0.61)
        channels = json.loads(row["channels"])
        self.assertEqual(channels[0]["channel_id"], "pressure_mpa")
        self.assertEqual(channels[0]["scale_id"], "scale_primary")


if __name__ == "__main__":
    unittest.main()
