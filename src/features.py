# features.py
#import pyshark
import numpy as np
from collections import defaultdict
import time

class CICFlowFeatureExtractor:
    """
    Flow-based extractor inspired by CICFlowMeter.
    """
    def __init__(self, feature_names, timeout=10):
        self.feature_names = feature_names
        self.timeout = timeout
        self.flows = defaultdict(list)
        self.flow_start_time = {}

    def get_flow_id(self, pkt):
        try:
            proto = pkt.transport_layer
            ip_src = pkt.ip.src
            ip_dst = pkt.ip.dst
            sport = pkt[pkt.transport_layer].srcport
            dport = pkt[pkt.transport_layer].dstport
            return f"{ip_src}-{ip_dst}-{sport}-{dport}-{proto}"
        except:
            return None

    def update_flow(self, pkt, flow_id):
        now = time.time()
        length = int(pkt.length)
        pkt_info = {'time': now, 'length': length}
        if flow_id not in self.flow_start_time:
            self.flow_start_time[flow_id] = now
        self.flows[flow_id].append(pkt_info)

    def extract_features(self, flow_id):
        pkts = self.flows[flow_id]
        times = [p['time'] for p in pkts]
        lengths = [p['length'] for p in pkts]
        duration = times[-1] - times[0] if len(times) > 1 else 0
        total_pkts = len(lengths)
        total_bytes = sum(lengths)

        pkt_len_max = max(lengths) if lengths else 0
        pkt_len_min = min(lengths) if lengths else 0
        pkt_len_mean = np.mean(lengths) if lengths else 0
        pkt_len_std = np.std(lengths) if lengths else 0
        pkt_len_var = np.var(lengths) if lengths else 0

        iat = np.diff(times)
        flow_iat_mean = np.mean(iat) if len(iat) else 0
        flow_iat_std = np.std(iat) if len(iat) else 0
        flow_iat_max = np.max(iat) if len(iat) else 0
        flow_iat_min = np.min(iat) if len(iat) else 0

        # Placeholder values for direction-aware features
        fwd_pkts = total_pkts // 2
        bwd_pkts = total_pkts - fwd_pkts
        fwd_bytes = total_bytes // 2
        bwd_bytes = total_bytes - fwd_bytes

        flow_byts_s = total_bytes / duration if duration > 0 else 0
        flow_pkts_s = total_pkts / duration if duration > 0 else 0

        features_dict = {
            'Flow Duration': duration,
            'Total Fwd Packets': fwd_pkts,
            'Total Backward Packets': bwd_pkts,
            'Total Length of Fwd Packets': fwd_bytes,
            'Total Length of Bwd Packets': bwd_bytes,
            'Total Length of Fwd and Bwd Packets': total_bytes,
            'Fwd Packet Length Max': pkt_len_max,
            'Fwd Packet Length Min': pkt_len_min,
            'Fwd Packet Length Mean': pkt_len_mean,
            'Fwd Packet Length Std': pkt_len_std,
            'Bwd Packet Length Max': pkt_len_max,
            'Bwd Packet Length Min': pkt_len_min,
            'Bwd Packet Length Mean': pkt_len_mean,
            'Bwd Packet Length Std': pkt_len_std,
            'Flow Bytes/s': flow_byts_s,
            'Flow Packets/s': flow_pkts_s,
            'Flow IAT Mean': flow_iat_mean,
            'Flow IAT Std': flow_iat_std,
            'Flow IAT Max': flow_iat_max,
            'Flow IAT Min': flow_iat_min,
            'Packet Length Mean': pkt_len_mean,
            'Packet Length Std': pkt_len_std,
            'Packet Length Variance': pkt_len_var,
            # ... (Add more CICFlowMeter-style metrics as needed)
        }

        aligned = [features_dict.get(f, 0) for f in self.feature_names]
        return np.array(aligned)

    def process_packet(self, pkt):
        flow_id = self.get_flow_id(pkt)
        if flow_id:
            self.update_flow(pkt, flow_id)
            now = time.time()
            if now - self.flow_start_time[flow_id] > self.timeout:
                features = self.extract_features(flow_id)
                del self.flows[flow_id]
                del self.flow_start_time[flow_id]
                return features
        return None
