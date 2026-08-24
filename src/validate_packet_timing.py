from pathlib import Path
import json
from mirage_fl import write_test_pcap, pcap_timestamp_dilate, pcap_invariants

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'packet_validation'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = OUT / 'format_test_input.pcap'
    dst = OUT / 'format_test_timing_x1p75.pcap'
    write_test_pcap(src, n=24)
    pcap_timestamp_dilate(src, dst, 1.75)
    inv = pcap_invariants(src, dst)
    inv['note'] = ('Software-format validation only; this small test capture is not an experimental dataset. '
                   'Packet bytes are unchanged; only PCAP record timestamps are dilated.')
    (OUT / 'validation.json').write_text(json.dumps(inv, indent=2))
    print(json.dumps(inv, indent=2))


if __name__ == '__main__':
    main()
