# Datasets

DATASET_DEFAULT_CONFIG = {
    "THEIA_E5": {
        "raw_dir": "",
        "database": "theia_e5",
        "database_all_file": "theia_e5",
        # "database_all_file": "theia_e5_all", # NOTE: the whole dataset is too huge
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2019-05",
        "start_end_day_range": (8, 18),
        "train_files": ["graph_8", "graph_9", "graph_10"],
        "val_files": ["graph_11"],
        "test_files": ["graph_14", "graph_15"],
        "unused_files": ["graph_12", "graph_13", "graph_16", "graph_17"],
        "ground_truth_relative_path": [
            "E5-THEIA/node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv"
        ],
        "attack_to_time_window": [
            [
                "E5-THEIA/node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv",
                "2019-05-15 14:47:00",
                "2019-05-15 15:08:00",
            ],
        ],
    },
    "THEIA_E3": {
        "raw_dir": "",
        "database": "theia_e3",
        "database_all_file": "theia_e3",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2018-04",
        "start_end_day_range": (2, 14),
        "train_files": [
            "graph_2",
            "graph_3",
            "graph_4",
            "graph_5",
            "graph_6",
            "graph_7",
            "graph_8",
        ],
        "val_files": ["graph_9"],
        "test_files": ["graph_10", "graph_12", "graph_13"],
        "unused_files": ["graph_11"],
        "ground_truth_relative_path": [
            "E3-THEIA/node_Browser_Extension_Drakon_Dropper.csv",
            "E3-THEIA/node_Firefox_Backdoor_Drakon_In_Memory.csv",
            # "E3-THEIA/node_Phishing_E_mail_Executable_Attachment.csv", # attack failed so we don't use it
            # "E3-THEIA/node_Phishing_E_mail_Link.csv" # attack only at network level, not system
        ],
        "attack_to_time_window": [
            [
                "E3-THEIA/node_Browser_Extension_Drakon_Dropper.csv",
                "2018-04-12 12:40:00",
                "2018-04-12 13:30:00",
            ],
            [
                "E3-THEIA/node_Firefox_Backdoor_Drakon_In_Memory.csv",
                "2018-04-10 14:30:00",
                "2018-04-10 15:00:00",
            ],
        ],
    },
    "CADETS_E5": {
        "raw_dir": "",
        "database": "cadets_e5",
        "database_all_file": "cadets_e5",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2019-05",
        "start_end_day_range": (8, 18),
        "train_files": ["graph_8", "graph_9", "graph_11"],
        "val_files": ["graph_12"],
        "test_files": ["graph_16", "graph_17"],
        "unused_files": ["graph_15", "graph_10", "graph_13", "graph_14"],
        "ground_truth_relative_path": [
            "E5-CADETS/node_Nginx_Drakon_APT.csv",
            "E5-CADETS/node_Nginx_Drakon_APT_17.csv",
        ],
        "attack_to_time_window": [
            ["E5-CADETS/node_Nginx_Drakon_APT.csv", "2019-05-16 09:31:00", "2019-05-16 10:12:00"],
            [
                "E5-CADETS/node_Nginx_Drakon_APT_17.csv",
                "2019-05-17 10:15:00",
                "2019-05-17 15:33:00",
            ],
        ],
    },
    "CADETS_E3": {
        "raw_dir": "",
        "database": "cadets_e3",
        "database_all_file": "cadets_e3",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2018-04",
        "start_end_day_range": (2, 14),
        "train_files": [
            "graph_2",
            "graph_3",
            "graph_4",
            "graph_5",
            "graph_7",
            "graph_8",
            "graph_9",
        ],
        "val_files": ["graph_10"],
        "test_files": ["graph_6", "graph_11", "graph_12", "graph_13"],
        "unused_files": [],
        "ground_truth_relative_path": [
            # "E3-CADETS/node_E_mail_Server.csv",
            "E3-CADETS/node_Nginx_Backdoor_06.csv",
            # "E3-CADETS/node_Nginx_Backdoor_11.csv",
            "E3-CADETS/node_Nginx_Backdoor_12.csv",
            "E3-CADETS/node_Nginx_Backdoor_13.csv",
        ],
        "attack_to_time_window": [
            ["E3-CADETS/node_Nginx_Backdoor_06.csv", "2018-04-06 11:20:00", "2018-04-06 12:09:00"],
            # ["E3-CADETS/node_Nginx_Backdoor_11.csv" , '2018-04-11 15:07:00', '2018-04-11 15:16:00'],
            ["E3-CADETS/node_Nginx_Backdoor_12.csv", "2018-04-12 13:59:00", "2018-04-12 14:39:00"],
            ["E3-CADETS/node_Nginx_Backdoor_13.csv", "2018-04-13 09:03:00", "2018-04-13 09:16:00"],
        ],
    },
    "CIC_IDS_2017": {
        "raw_dir": "",
        "database": "cic_ids_2017",
        "database_all_file": "cic_ids_2017",
        "num_node_types": 1,
        "num_edge_types": 3,
        "year_month": "2017-07",
        "start_end_day_range": (3, 8),
        "timestamp_unit": "ns",
        "train_files": ["graph_3"],
        "val_files": ["graph_4"],
        "test_files": ["graph_5", "graph_6", "graph_7"],
        "unused_files": [],
        "ground_truth_relative_path": [
            "CIC-IDS-2017/node_ftp_patator_tue.csv",
            "CIC-IDS-2017/node_ssh_patator_tue.csv",
            "CIC-IDS-2017/node_dos_slowloris_wed.csv",
            "CIC-IDS-2017/node_dos_slowhttptest_wed.csv",
            "CIC-IDS-2017/node_dos_hulk_wed.csv",
            "CIC-IDS-2017/node_dos_goldeneye_wed.csv",
            "CIC-IDS-2017/node_heartbleed_wed.csv",
            "CIC-IDS-2017/node_web_bruteforce_thu.csv",
            "CIC-IDS-2017/node_web_xss_thu.csv",
            "CIC-IDS-2017/node_web_sqli_thu.csv",
            "CIC-IDS-2017/node_infiltration_step1_thu.csv",
            "CIC-IDS-2017/node_infiltration_cooldisk_thu.csv",
            "CIC-IDS-2017/node_infiltration_step2_thu.csv",
            "CIC-IDS-2017/node_botnet_fri.csv",
            "CIC-IDS-2017/node_portscan_fri.csv",
            "CIC-IDS-2017/node_ddos_loit_fri.csv",
        ],
        "attack_to_time_window": [
            # Tuesday: FTP-Patator 9:20-10:20 AM EDT = 13:20-14:20 UTC
            ["CIC-IDS-2017/node_ftp_patator_tue.csv", "2017-07-04 09:20:00", "2017-07-04 10:20:00"],
            # Tuesday: SSH-Patator 14:00-15:00 EDT = 18:00-19:00 UTC
            ["CIC-IDS-2017/node_ssh_patator_tue.csv", "2017-07-04 14:00:00", "2017-07-04 15:00:00"],
            # Wednesday: DoS Slowloris 9:47-10:10
            ["CIC-IDS-2017/node_dos_slowloris_wed.csv", "2017-07-05 09:47:00", "2017-07-05 10:10:00"],
            # Wednesday: DoS Slowhttptest 10:14-10:35
            ["CIC-IDS-2017/node_dos_slowhttptest_wed.csv", "2017-07-05 10:14:00", "2017-07-05 10:35:00"],
            # Wednesday: DoS Hulk 10:43-11:00
            ["CIC-IDS-2017/node_dos_hulk_wed.csv", "2017-07-05 10:43:00", "2017-07-05 11:00:00"],
            # Wednesday: DoS GoldenEye 11:10-11:23
            ["CIC-IDS-2017/node_dos_goldeneye_wed.csv", "2017-07-05 11:10:00", "2017-07-05 11:23:00"],
            # Wednesday: Heartbleed 15:12-15:32
            ["CIC-IDS-2017/node_heartbleed_wed.csv", "2017-07-05 15:12:00", "2017-07-05 15:32:00"],
            # Thursday: Web Brute Force 9:20-10:00
            ["CIC-IDS-2017/node_web_bruteforce_thu.csv", "2017-07-06 09:20:00", "2017-07-06 10:00:00"],
            # Thursday: Web XSS 10:15-10:35
            ["CIC-IDS-2017/node_web_xss_thu.csv", "2017-07-06 10:15:00", "2017-07-06 10:35:00"],
            # Thursday: Web SQL Injection 10:40-10:42
            ["CIC-IDS-2017/node_web_sqli_thu.csv", "2017-07-06 10:40:00", "2017-07-06 10:42:00"],
            # Thursday: Infiltration step 1 (Metasploit Vista) 14:19-14:35
            ["CIC-IDS-2017/node_infiltration_step1_thu.csv", "2017-07-06 14:19:00", "2017-07-06 14:35:00"],
            # Thursday: Infiltration Cool Disk MAC 14:53-15:00
            ["CIC-IDS-2017/node_infiltration_cooldisk_thu.csv", "2017-07-06 14:53:00", "2017-07-06 15:00:00"],
            # Thursday: Infiltration step 2 (Vista portscan) 15:04-15:45
            ["CIC-IDS-2017/node_infiltration_step2_thu.csv", "2017-07-06 15:04:00", "2017-07-06 15:45:00"],
            # Friday: Botnet ARES 10:02-11:02
            ["CIC-IDS-2017/node_botnet_fri.csv", "2017-07-07 10:02:00", "2017-07-07 11:02:00"],
            # Friday: Port Scan 13:55-15:29
            ["CIC-IDS-2017/node_portscan_fri.csv", "2017-07-07 13:55:00", "2017-07-07 15:29:00"],
            # Friday: DDoS LOIT 15:56-16:16
            ["CIC-IDS-2017/node_ddos_loit_fri.csv", "2017-07-07 15:56:00", "2017-07-07 16:16:00"],
        ],
    },
    # CIC-IDS-2017 variant with per-attack test graphs
    # Each test attack gets its own graph folder containing full day benign + that attack only
    "CIC_IDS_2017_PER_ATTACK": {
        "raw_dir": "",
        "database": "cic_ids_2017",
        "database_all_file": "cic_ids_2017",
        "num_node_types": 1,
        "num_edge_types": 3,
        "year_month": "2017-07",
        "start_end_day_range": (3, 8),
        "timestamp_unit": "ns",
        "per_attack_test_graphs": True,  # Flag to enable per-attack graph generation
        "train_files": ["graph_3"],
        "val_files": ["graph_4"],
        # Test files: one per attack (14 total: 5 Wed + 6 Thu + 3 Fri)
        "test_files": [
            # Wednesday attacks (day 5)
            "graph_5_dos_slowloris",
            "graph_5_dos_slowhttptest",
            "graph_5_dos_hulk",
            "graph_5_dos_goldeneye",
            "graph_5_heartbleed",
            # Thursday attacks (day 6)
            "graph_6_web_bruteforce",
            "graph_6_web_xss",
            "graph_6_web_sqli",
            "graph_6_infiltration_step1",
            "graph_6_infiltration_cooldisk",
            "graph_6_infiltration_step2",
            # Friday attacks (day 7)
            "graph_7_botnet",
            "graph_7_portscan",
            "graph_7_ddos_loit",
        ],
        "unused_files": [],
        # Ground truth for test attacks only (excludes Tuesday val attacks)
        "ground_truth_relative_path": [
            "CIC-IDS-2017/node_dos_slowloris_wed.csv",
            "CIC-IDS-2017/node_dos_slowhttptest_wed.csv",
            "CIC-IDS-2017/node_dos_hulk_wed.csv",
            "CIC-IDS-2017/node_dos_goldeneye_wed.csv",
            "CIC-IDS-2017/node_heartbleed_wed.csv",
            "CIC-IDS-2017/node_web_bruteforce_thu.csv",
            "CIC-IDS-2017/node_web_xss_thu.csv",
            "CIC-IDS-2017/node_web_sqli_thu.csv",
            "CIC-IDS-2017/node_infiltration_step1_thu.csv",
            "CIC-IDS-2017/node_infiltration_cooldisk_thu.csv",
            "CIC-IDS-2017/node_infiltration_step2_thu.csv",
            "CIC-IDS-2017/node_botnet_fri.csv",
            "CIC-IDS-2017/node_portscan_fri.csv",
            "CIC-IDS-2017/node_ddos_loit_fri.csv",
        ],
        # Attack time windows (test attacks only, same order as ground_truth)
        "attack_to_time_window": [
            # Wednesday: DoS Slowloris 9:47-10:10
            ["CIC-IDS-2017/node_dos_slowloris_wed.csv", "2017-07-05 09:47:00", "2017-07-05 10:10:00"],
            # Wednesday: DoS Slowhttptest 10:14-10:35
            ["CIC-IDS-2017/node_dos_slowhttptest_wed.csv", "2017-07-05 10:14:00", "2017-07-05 10:35:00"],
            # Wednesday: DoS Hulk 10:43-11:00
            ["CIC-IDS-2017/node_dos_hulk_wed.csv", "2017-07-05 10:43:00", "2017-07-05 11:00:00"],
            # Wednesday: DoS GoldenEye 11:10-11:23
            ["CIC-IDS-2017/node_dos_goldeneye_wed.csv", "2017-07-05 11:10:00", "2017-07-05 11:23:00"],
            # Wednesday: Heartbleed 15:12-15:32
            ["CIC-IDS-2017/node_heartbleed_wed.csv", "2017-07-05 15:12:00", "2017-07-05 15:32:00"],
            # Thursday: Web Brute Force 9:20-10:00
            ["CIC-IDS-2017/node_web_bruteforce_thu.csv", "2017-07-06 09:20:00", "2017-07-06 10:00:00"],
            # Thursday: Web XSS 10:15-10:35
            ["CIC-IDS-2017/node_web_xss_thu.csv", "2017-07-06 10:15:00", "2017-07-06 10:35:00"],
            # Thursday: Web SQL Injection 10:40-10:42
            ["CIC-IDS-2017/node_web_sqli_thu.csv", "2017-07-06 10:40:00", "2017-07-06 10:42:00"],
            # Thursday: Infiltration step 1 (Metasploit Vista) 14:19-14:35
            ["CIC-IDS-2017/node_infiltration_step1_thu.csv", "2017-07-06 14:19:00", "2017-07-06 14:35:00"],
            # Thursday: Infiltration Cool Disk MAC 14:53-15:00
            ["CIC-IDS-2017/node_infiltration_cooldisk_thu.csv", "2017-07-06 14:53:00", "2017-07-06 15:00:00"],
            # Thursday: Infiltration step 2 (Vista portscan) 15:04-15:45
            ["CIC-IDS-2017/node_infiltration_step2_thu.csv", "2017-07-06 15:04:00", "2017-07-06 15:45:00"],
            # Friday: Botnet ARES 10:02-11:02
            ["CIC-IDS-2017/node_botnet_fri.csv", "2017-07-07 10:02:00", "2017-07-07 11:02:00"],
            # Friday: Port Scan 13:55-15:29
            ["CIC-IDS-2017/node_portscan_fri.csv", "2017-07-07 13:55:00", "2017-07-07 15:29:00"],
            # Friday: DDoS LOIT 15:56-16:16
            ["CIC-IDS-2017/node_ddos_loit_fri.csv", "2017-07-07 15:56:00", "2017-07-07 16:16:00"],
        ],
        # Mapping from test_file to attack_time_window_index (as list of tuples for YACS compatibility)
        # Used by build_magic_graphs to know which attack goes with which test_file
        "test_file_to_attack_idx": [
            ("graph_5_dos_slowloris", 0),
            ("graph_5_dos_slowhttptest", 1),
            ("graph_5_dos_hulk", 2),
            ("graph_5_dos_goldeneye", 3),
            ("graph_5_heartbleed", 4),
            ("graph_6_web_bruteforce", 5),
            ("graph_6_web_xss", 6),
            ("graph_6_web_sqli", 7),
            ("graph_6_infiltration_step1", 8),
            ("graph_6_infiltration_cooldisk", 9),
            ("graph_6_infiltration_step2", 10),
            ("graph_7_botnet", 11),
            ("graph_7_portscan", 12),
            ("graph_7_ddos_loit", 13),
        ],
    },
    # ── HyperVision (all 43 attacks across 7 subclasses) ──────────────────
    # Packet-level network data from the HyperVision dataset.  9 edge types,
    # 1 node type (netflow / IP addresses).  Timestamps are microseconds
    # converted to nanoseconds with synthetic day offsets starting 2024-01-01.
    #
    # Day  1       = training: deduplicated benign rows from all 43 files
    # Days  2 –  8 = validation: 1 attack per subclass (highest # windows)
    # Days  9 – 44 = testing: remaining 36 attacks, one per day
    #
    # Day numbers > 31 roll into February via timedelta (handled by
    # _day_to_dates in build_magic_graphs.py).
    "HYPERVISION": {
        "raw_dir": "",
        "database": "hypervision",
        "database_all_file": "hypervision",
        "num_node_types": 1,
        "num_edge_types": 9,
        "year_month": "2024-01",
        "start_end_day_range": (1, 45),
        "timestamp_unit": "ns",
        "train_files": ["graph_1"],
        "val_files": [ "graph_1"],
        "test_files": [
            "graph_2", "graph_3", "graph_4", "graph_5",
            "graph_6", "graph_7", "graph_8", "graph_9", "graph_10", "graph_11", "graph_12", "graph_13",
            "graph_14", "graph_15", "graph_16", "graph_17", "graph_18",
            "graph_19", "graph_20",
            "graph_21", "graph_22", "graph_23", "graph_24", "graph_25", "graph_26",
            "graph_27", "graph_28", "graph_29", "graph_30", "graph_31", "graph_32",
            "graph_33", "graph_34", "graph_35", "graph_36", "graph_37", "graph_38",
            "graph_39", "graph_40", "graph_41",
            "graph_42", "graph_43", "graph_44",
        ],
        "unused_files": [],
        "ground_truth_relative_path": [
            # Validation attacks (days 2-8)
            "HyperVision/node_crossfiresm.csv",
            "HyperVision/node_sshpwdla.csv",
            "HyperVision/node_ackport.csv",
            "HyperVision/node_charrdos.csv",
            "HyperVision/node_sqlscan.csv",
            "HyperVision/node_ssh_lrscan.csv",
            "HyperVision/node_icmpsdos.csv",
            # Test attacks (days 9-44)
            "HyperVision/node_crossfirela.csv",
            "HyperVision/node_crossfiremd.csv",
            "HyperVision/node_lrtcpdos02.csv",
            "HyperVision/node_lrtcpdos05.csv",
            "HyperVision/node_lrtcpdos10.csv",
            "HyperVision/node_sshpwdmd.csv",
            "HyperVision/node_sshpwdsm.csv",
            "HyperVision/node_telnetpwdla.csv",
            "HyperVision/node_telnetpwdmd.csv",
            "HyperVision/node_telnetpwdsm.csv",
            "HyperVision/node_ipidaddr.csv",
            "HyperVision/node_ipidport.csv",
            "HyperVision/node_cldaprdos.csv",
            "HyperVision/node_dnsrdos.csv",
            "HyperVision/node_memcachedrdos.csv",
            "HyperVision/node_ntprdos.csv",
            "HyperVision/node_riprdos.csv",
            "HyperVision/node_ssdprdos.csv",
            "HyperVision/node_dnsscan.csv",
            "HyperVision/node_httpscan.csv",
            "HyperVision/node_httpsscan.csv",
            "HyperVision/node_icmpscan.csv",
            "HyperVision/node_ntpscan.csv",
            "HyperVision/node_sshscan.csv",
            "HyperVision/node_dns_lrscan.csv",
            "HyperVision/node_http_lrscan.csv",
            "HyperVision/node_icmp_lrscan.csv",
            "HyperVision/node_netbios_lrscan.csv",
            "HyperVision/node_rdp_lrscan.csv",
            "HyperVision/node_smtp_lrscan.csv",
            "HyperVision/node_snmp_lrscan.csv",
            "HyperVision/node_telnet_lrscan.csv",
            "HyperVision/node_vlc_lrscan.csv",
            "HyperVision/node_rstsdos.csv",
            "HyperVision/node_synsdos.csv",
            "HyperVision/node_udpsdos.csv",
        ],
        "attack_to_time_window": [
            # Test (days 2-8)
            ["HyperVision/node_crossfiresm.csv",  "2024-01-02 00:00:29", "2024-01-02 00:00:45"],
            ["HyperVision/node_sshpwdla.csv",     "2024-01-03 00:00:34", "2024-01-03 00:00:41"],
            ["HyperVision/node_ackport.csv",      "2024-01-04 00:00:17", "2024-01-04 00:00:50"],
            ["HyperVision/node_charrdos.csv",     "2024-01-05 00:00:05", "2024-01-05 00:00:41"],
            ["HyperVision/node_sqlscan.csv",      "2024-01-06 00:00:23", "2024-01-06 00:00:57"],
            ["HyperVision/node_ssh_lrscan.csv",   "2024-01-07 00:00:00", "2024-01-07 00:00:36"],
            ["HyperVision/node_icmpsdos.csv",     "2024-01-08 00:00:04", "2024-01-08 00:00:38"],
            # Test: encrypted_flooding_traffic/link_flooding (days 9-13)
            ["HyperVision/node_crossfirela.csv",  "2024-01-09 00:00:09", "2024-01-09 00:00:37"],
            ["HyperVision/node_crossfiremd.csv",  "2024-01-10 00:00:00", "2024-01-10 00:00:28"],
            ["HyperVision/node_lrtcpdos02.csv",   "2024-01-11 00:00:18", "2024-01-11 00:00:54"],
            ["HyperVision/node_lrtcpdos05.csv",   "2024-01-12 00:00:14", "2024-01-12 00:00:51"],
            ["HyperVision/node_lrtcpdos10.csv",   "2024-01-13 00:00:17", "2024-01-13 00:00:49"],
            # Test: encrypted_flooding_traffic/password_cracking (days 14-18)
            ["HyperVision/node_sshpwdmd.csv",     "2024-01-14 00:00:00", "2024-01-14 00:00:29"],
            ["HyperVision/node_sshpwdsm.csv",     "2024-01-15 00:00:56", "2024-01-15 00:01:04"],
            ["HyperVision/node_telnetpwdla.csv",  "2024-01-16 00:00:35", "2024-01-16 00:00:47"],
            ["HyperVision/node_telnetpwdmd.csv",  "2024-01-17 00:00:35", "2024-01-17 00:00:47"],
            ["HyperVision/node_telnetpwdsm.csv",  "2024-01-18 00:00:00", "2024-01-18 00:00:31"],
            # Test: encrypted_flooding_traffic/ssh_inject (days 19-20)
            ["HyperVision/node_ipidaddr.csv",     "2024-01-19 00:00:00", "2024-01-19 00:00:35"],
            ["HyperVision/node_ipidport.csv",     "2024-01-20 00:00:25", "2024-01-20 00:00:59"],
            # Test: traditional_brute_force_attack/amplification_attack (days 21-26)
            ["HyperVision/node_cldaprdos.csv",    "2024-01-21 00:00:03", "2024-01-21 00:00:38"],
            ["HyperVision/node_dnsrdos.csv",      "2024-01-22 00:00:05", "2024-01-22 00:00:40"],
            ["HyperVision/node_memcachedrdos.csv", "2024-01-23 00:00:02", "2024-01-23 00:00:35"],
            ["HyperVision/node_ntprdos.csv",      "2024-01-24 00:00:04", "2024-01-24 00:00:38"],
            ["HyperVision/node_riprdos.csv",      "2024-01-25 00:00:09", "2024-01-25 00:00:42"],
            ["HyperVision/node_ssdprdos.csv",     "2024-01-26 00:00:06", "2024-01-26 00:00:39"],
            # Test: traditional_brute_force_attack/brute_scanning (days 27-32)
            ["HyperVision/node_dnsscan.csv",      "2024-01-27 00:00:00", "2024-01-27 00:00:30"],
            ["HyperVision/node_httpscan.csv",     "2024-01-28 00:00:00", "2024-01-28 00:00:32"],
            ["HyperVision/node_httpsscan.csv",    "2024-01-29 00:00:01", "2024-01-29 00:00:34"],
            ["HyperVision/node_icmpscan.csv",     "2024-01-30 00:00:00", "2024-01-30 00:00:34"],
            ["HyperVision/node_ntpscan.csv",      "2024-01-31 00:00:01", "2024-01-31 00:00:30"],
            ["HyperVision/node_sshscan.csv",      "2024-02-01 00:00:00", "2024-02-01 00:02:03"],
            # Test: traditional_brute_force_attack/probing_vulnerable_application (days 33-41)
            ["HyperVision/node_dns_lrscan.csv",   "2024-02-02 00:00:00", "2024-02-02 00:00:29"],
            ["HyperVision/node_http_lrscan.csv",  "2024-02-03 00:00:00", "2024-02-03 00:00:30"],
            ["HyperVision/node_icmp_lrscan.csv",  "2024-02-04 00:00:03", "2024-02-04 00:00:30"],
            ["HyperVision/node_netbios_lrscan.csv", "2024-02-05 00:00:00", "2024-02-05 00:00:29"],
            ["HyperVision/node_rdp_lrscan.csv",   "2024-02-06 00:00:03", "2024-02-06 00:00:29"],
            ["HyperVision/node_smtp_lrscan.csv",  "2024-02-07 00:00:00", "2024-02-07 00:00:28"],
            ["HyperVision/node_snmp_lrscan.csv",  "2024-02-08 00:00:00", "2024-02-08 00:00:28"],
            ["HyperVision/node_telnet_lrscan.csv", "2024-02-09 00:00:03", "2024-02-09 00:00:27"],
            ["HyperVision/node_vlc_lrscan.csv",   "2024-02-10 00:00:00", "2024-02-10 00:00:28"],
            # Test: traditional_brute_force_attack/source_spoof (days 42-44)
            ["HyperVision/node_rstsdos.csv",      "2024-02-11 00:00:01", "2024-02-11 00:00:34"],
            ["HyperVision/node_synsdos.csv",      "2024-02-12 00:00:09", "2024-02-12 00:00:42"],
            ["HyperVision/node_udpsdos.csv",      "2024-02-13 00:00:00", "2024-02-13 00:00:33"],
        ],
    },
    # HyperVision variant with per-attack test graphs.
    # Each test attack gets its own graph folder for isolated per-attack evaluation.
    "HYPERVISION_PER_ATTACK": {
        "raw_dir": "",
        "database": "hypervision",
        "database_all_file": "hypervision",
        "num_node_types": 1,
        "num_edge_types": 9,
        "year_month": "2024-01",
        "start_end_day_range": (1, 45),
        "timestamp_unit": "ns",
        "per_attack_test_graphs": True,
        "train_files": ["graph_1"],
        "val_files": ["graph_1"],
        "test_files": [
            "graph_2",
            "graph_3",
            "graph_4",
            "graph_5",
            "graph_6",
            "graph_7",
            "graph_8",
            "graph_9_crossfirela",
            "graph_10_crossfiremd",
            "graph_11_lrtcpdos02",
            "graph_12_lrtcpdos05",
            "graph_13_lrtcpdos10",
            "graph_14_sshpwdmd",
            "graph_15_sshpwdsm",
            "graph_16_telnetpwdla",
            "graph_17_telnetpwdmd",
            "graph_18_telnetpwdsm",
            "graph_19_ipidaddr",
            "graph_20_ipidport",
            "graph_21_cldaprdos",
            "graph_22_dnsrdos",
            "graph_23_memcachedrdos",
            "graph_24_ntprdos",
            "graph_25_riprdos",
            "graph_26_ssdprdos",
            "graph_27_dnsscan",
            "graph_28_httpscan",
            "graph_29_httpsscan",
            "graph_30_icmpscan",
            "graph_31_ntpscan",
            "graph_32_sshscan",
            "graph_33_dns_lrscan",
            "graph_34_http_lrscan",
            "graph_35_icmp_lrscan",
            "graph_36_netbios_lrscan",
            "graph_37_rdp_lrscan",
            "graph_38_smtp_lrscan",
            "graph_39_snmp_lrscan",
            "graph_40_telnet_lrscan",
            "graph_41_vlc_lrscan",
            "graph_42_rstsdos",
            "graph_43_synsdos",
            "graph_44_udpsdos",
        ],
        "unused_files": [],
        "ground_truth_relative_path": [
            "HyperVision/node_crossfiresm.csv",
            "HyperVision/node_sshpwdla.csv",
            "HyperVision/node_ackport.csv",
            "HyperVision/node_charrdos.csv",
            "HyperVision/node_sqlscan.csv",
            "HyperVision/node_ssh_lrscan.csv",
            "HyperVision/node_icmpsdos.csv",
            "HyperVision/node_crossfirela.csv",
            "HyperVision/node_crossfiremd.csv",
            "HyperVision/node_lrtcpdos02.csv",
            "HyperVision/node_lrtcpdos05.csv",
            "HyperVision/node_lrtcpdos10.csv",
            "HyperVision/node_sshpwdmd.csv",
            "HyperVision/node_sshpwdsm.csv",
            "HyperVision/node_telnetpwdla.csv",
            "HyperVision/node_telnetpwdmd.csv",
            "HyperVision/node_telnetpwdsm.csv",
            "HyperVision/node_ipidaddr.csv",
            "HyperVision/node_ipidport.csv",
            "HyperVision/node_cldaprdos.csv",
            "HyperVision/node_dnsrdos.csv",
            "HyperVision/node_memcachedrdos.csv",
            "HyperVision/node_ntprdos.csv",
            "HyperVision/node_riprdos.csv",
            "HyperVision/node_ssdprdos.csv",
            "HyperVision/node_dnsscan.csv",
            "HyperVision/node_httpscan.csv",
            "HyperVision/node_httpsscan.csv",
            "HyperVision/node_icmpscan.csv",
            "HyperVision/node_ntpscan.csv",
            "HyperVision/node_sshscan.csv",
            "HyperVision/node_dns_lrscan.csv",
            "HyperVision/node_http_lrscan.csv",
            "HyperVision/node_icmp_lrscan.csv",
            "HyperVision/node_netbios_lrscan.csv",
            "HyperVision/node_rdp_lrscan.csv",
            "HyperVision/node_smtp_lrscan.csv",
            "HyperVision/node_snmp_lrscan.csv",
            "HyperVision/node_telnet_lrscan.csv",
            "HyperVision/node_vlc_lrscan.csv",
            "HyperVision/node_rstsdos.csv",
            "HyperVision/node_synsdos.csv",
            "HyperVision/node_udpsdos.csv",
        ],
        "attack_to_time_window": [
            ["HyperVision/node_crossfiresm.csv",  "2024-01-02 00:00:29", "2024-01-02 00:00:45"],
            ["HyperVision/node_sshpwdla.csv",     "2024-01-03 00:00:34", "2024-01-03 00:00:41"],
            ["HyperVision/node_ackport.csv",      "2024-01-04 00:00:17", "2024-01-04 00:00:50"],
            ["HyperVision/node_charrdos.csv",     "2024-01-05 00:00:05", "2024-01-05 00:00:41"],
            ["HyperVision/node_sqlscan.csv",      "2024-01-06 00:00:23", "2024-01-06 00:00:57"],
            ["HyperVision/node_ssh_lrscan.csv",   "2024-01-07 00:00:00", "2024-01-07 00:00:36"],
            ["HyperVision/node_icmpsdos.csv",     "2024-01-08 00:00:04", "2024-01-08 00:00:38"],
            ["HyperVision/node_crossfirela.csv",  "2024-01-09 00:00:09", "2024-01-09 00:00:37"],
            ["HyperVision/node_crossfiremd.csv",  "2024-01-10 00:00:00", "2024-01-10 00:00:28"],
            ["HyperVision/node_lrtcpdos02.csv",   "2024-01-11 00:00:18", "2024-01-11 00:00:54"],
            ["HyperVision/node_lrtcpdos05.csv",   "2024-01-12 00:00:14", "2024-01-12 00:00:51"],
            ["HyperVision/node_lrtcpdos10.csv",   "2024-01-13 00:00:17", "2024-01-13 00:00:49"],
            ["HyperVision/node_sshpwdmd.csv",     "2024-01-14 00:00:00", "2024-01-14 00:00:29"],
            ["HyperVision/node_sshpwdsm.csv",     "2024-01-15 00:00:56", "2024-01-15 00:01:04"],
            ["HyperVision/node_telnetpwdla.csv",  "2024-01-16 00:00:35", "2024-01-16 00:00:47"],
            ["HyperVision/node_telnetpwdmd.csv",  "2024-01-17 00:00:35", "2024-01-17 00:00:47"],
            ["HyperVision/node_telnetpwdsm.csv",  "2024-01-18 00:00:00", "2024-01-18 00:00:31"],
            ["HyperVision/node_ipidaddr.csv",     "2024-01-19 00:00:00", "2024-01-19 00:00:35"],
            ["HyperVision/node_ipidport.csv",     "2024-01-20 00:00:25", "2024-01-20 00:00:59"],
            ["HyperVision/node_cldaprdos.csv",    "2024-01-21 00:00:03", "2024-01-21 00:00:38"],
            ["HyperVision/node_dnsrdos.csv",      "2024-01-22 00:00:05", "2024-01-22 00:00:40"],
            ["HyperVision/node_memcachedrdos.csv", "2024-01-23 00:00:02", "2024-01-23 00:00:35"],
            ["HyperVision/node_ntprdos.csv",      "2024-01-24 00:00:04", "2024-01-24 00:00:38"],
            ["HyperVision/node_riprdos.csv",      "2024-01-25 00:00:09", "2024-01-25 00:00:42"],
            ["HyperVision/node_ssdprdos.csv",     "2024-01-26 00:00:06", "2024-01-26 00:00:39"],
            ["HyperVision/node_dnsscan.csv",      "2024-01-27 00:00:00", "2024-01-27 00:00:30"],
            ["HyperVision/node_httpscan.csv",     "2024-01-28 00:00:00", "2024-01-28 00:00:32"],
            ["HyperVision/node_httpsscan.csv",    "2024-01-29 00:00:01", "2024-01-29 00:00:34"],
            ["HyperVision/node_icmpscan.csv",     "2024-01-30 00:00:00", "2024-01-30 00:00:34"],
            ["HyperVision/node_ntpscan.csv",      "2024-01-31 00:00:01", "2024-01-31 00:00:30"],
            ["HyperVision/node_sshscan.csv",      "2024-02-01 00:00:00", "2024-02-01 00:02:03"],
            ["HyperVision/node_dns_lrscan.csv",   "2024-02-02 00:00:00", "2024-02-02 00:00:29"],
            ["HyperVision/node_http_lrscan.csv",  "2024-02-03 00:00:00", "2024-02-03 00:00:30"],
            ["HyperVision/node_icmp_lrscan.csv",  "2024-02-04 00:00:03", "2024-02-04 00:00:30"],
            ["HyperVision/node_netbios_lrscan.csv", "2024-02-05 00:00:00", "2024-02-05 00:00:29"],
            ["HyperVision/node_rdp_lrscan.csv",   "2024-02-06 00:00:03", "2024-02-06 00:00:29"],
            ["HyperVision/node_smtp_lrscan.csv",  "2024-02-07 00:00:00", "2024-02-07 00:00:28"],
            ["HyperVision/node_snmp_lrscan.csv",  "2024-02-08 00:00:00", "2024-02-08 00:00:28"],
            ["HyperVision/node_telnet_lrscan.csv", "2024-02-09 00:00:03", "2024-02-09 00:00:27"],
            ["HyperVision/node_vlc_lrscan.csv",   "2024-02-10 00:00:00", "2024-02-10 00:00:28"],
            ["HyperVision/node_rstsdos.csv",      "2024-02-11 00:00:01", "2024-02-11 00:00:34"],
            ["HyperVision/node_synsdos.csv",      "2024-02-12 00:00:09", "2024-02-12 00:00:42"],
            ["HyperVision/node_udpsdos.csv",      "2024-02-13 00:00:00", "2024-02-13 00:00:33"],
        ],
    },
    # HyperVision variant with per-attack test graphs.
    # Each test attack gets its own graph folder for isolated per-attack evaluation.
    "HYPERVISION_PER_ATTACK": {
        "raw_dir": "",
        "database": "hypervision",
        "database_all_file": "hypervision",
        "num_node_types": 1,
        "num_edge_types": 9,
        "year_month": "2024-01",
        "start_end_day_range": (1, 45),
        "timestamp_unit": "ns",
        "per_attack_test_graphs": True,
        "train_files": ["graph_1"],
        "val_files": [ "graph_1"],
        "test_files": [
            "graph_2_crossfiresm",
            "graph_3_sshpwdla",
            "graph_4_ackport",
            "graph_5_charrdos",
            "graph_6_sqlscan",
            "graph_7_ssh_lrscan",
            "graph_8_icmpsdos",
            "graph_9_crossfirela",
            "graph_10_crossfiremd",
            "graph_11_lrtcpdos02",
            "graph_12_lrtcpdos05",
            "graph_13_lrtcpdos10",
            "graph_14_sshpwdmd",
            "graph_15_sshpwdsm",
            "graph_16_telnetpwdla",
            "graph_17_telnetpwdmd",
            "graph_18_telnetpwdsm",
            "graph_19_ipidaddr",
            "graph_20_ipidport",
            "graph_21_cldaprdos",
            "graph_22_dnsrdos",
            "graph_23_memcachedrdos",
            "graph_24_ntprdos",
            "graph_25_riprdos",
            "graph_26_ssdprdos",
            "graph_27_dnsscan",
            "graph_28_httpscan",
            "graph_29_httpsscan",
            "graph_30_icmpscan",
            "graph_31_ntpscan",
            "graph_32_sshscan",
            "graph_33_dns_lrscan",
            "graph_34_http_lrscan",
            "graph_35_icmp_lrscan",
            "graph_36_netbios_lrscan",
            "graph_37_rdp_lrscan",
            "graph_38_smtp_lrscan",
            "graph_39_snmp_lrscan",
            "graph_40_telnet_lrscan",
            "graph_41_vlc_lrscan",
            "graph_42_rstsdos",
            "graph_43_synsdos",
            "graph_44_udpsdos",
        ],
        "unused_files": [],
        "ground_truth_relative_path": [
            "HyperVision/node_crossfiresm.csv",
            "HyperVision/node_sshpwdla.csv",
            "HyperVision/node_ackport.csv",
            "HyperVision/node_charrdos.csv",
            "HyperVision/node_sqlscan.csv",
            "HyperVision/node_ssh_lrscan.csv",
            "HyperVision/node_icmpsdos.csv",
            "HyperVision/node_crossfirela.csv",
            "HyperVision/node_crossfiremd.csv",
            "HyperVision/node_lrtcpdos02.csv",
            "HyperVision/node_lrtcpdos05.csv",
            "HyperVision/node_lrtcpdos10.csv",
            "HyperVision/node_sshpwdmd.csv",
            "HyperVision/node_sshpwdsm.csv",
            "HyperVision/node_telnetpwdla.csv",
            "HyperVision/node_telnetpwdmd.csv",
            "HyperVision/node_telnetpwdsm.csv",
            "HyperVision/node_ipidaddr.csv",
            "HyperVision/node_ipidport.csv",
            "HyperVision/node_cldaprdos.csv",
            "HyperVision/node_dnsrdos.csv",
            "HyperVision/node_memcachedrdos.csv",
            "HyperVision/node_ntprdos.csv",
            "HyperVision/node_riprdos.csv",
            "HyperVision/node_ssdprdos.csv",
            "HyperVision/node_dnsscan.csv",
            "HyperVision/node_httpscan.csv",
            "HyperVision/node_httpsscan.csv",
            "HyperVision/node_icmpscan.csv",
            "HyperVision/node_ntpscan.csv",
            "HyperVision/node_sshscan.csv",
            "HyperVision/node_dns_lrscan.csv",
            "HyperVision/node_http_lrscan.csv",
            "HyperVision/node_icmp_lrscan.csv",
            "HyperVision/node_netbios_lrscan.csv",
            "HyperVision/node_rdp_lrscan.csv",
            "HyperVision/node_smtp_lrscan.csv",
            "HyperVision/node_snmp_lrscan.csv",
            "HyperVision/node_telnet_lrscan.csv",
            "HyperVision/node_vlc_lrscan.csv",
            "HyperVision/node_rstsdos.csv",
            "HyperVision/node_synsdos.csv",
            "HyperVision/node_udpsdos.csv",
        ],
        "attack_to_time_window": [
            ["HyperVision/node_crossfiresm.csv",  "2024-01-02 00:00:29", "2024-01-02 00:00:45"],
            ["HyperVision/node_sshpwdla.csv",     "2024-01-03 00:00:34", "2024-01-03 00:00:41"],
            ["HyperVision/node_ackport.csv",      "2024-01-04 00:00:17", "2024-01-04 00:00:50"],
            ["HyperVision/node_charrdos.csv",     "2024-01-05 00:00:05", "2024-01-05 00:00:41"],
            ["HyperVision/node_sqlscan.csv",      "2024-01-06 00:00:23", "2024-01-06 00:00:57"],
            ["HyperVision/node_ssh_lrscan.csv",   "2024-01-07 00:00:00", "2024-01-07 00:00:36"],
            ["HyperVision/node_icmpsdos.csv",     "2024-01-08 00:00:04", "2024-01-08 00:00:38"],
            ["HyperVision/node_crossfirela.csv",  "2024-01-09 00:00:09", "2024-01-09 00:00:37"],
            ["HyperVision/node_crossfiremd.csv",  "2024-01-10 00:00:00", "2024-01-10 00:00:28"],
            ["HyperVision/node_lrtcpdos02.csv",   "2024-01-11 00:00:18", "2024-01-11 00:00:54"],
            ["HyperVision/node_lrtcpdos05.csv",   "2024-01-12 00:00:14", "2024-01-12 00:00:51"],
            ["HyperVision/node_lrtcpdos10.csv",   "2024-01-13 00:00:17", "2024-01-13 00:00:49"],
            ["HyperVision/node_sshpwdmd.csv",     "2024-01-14 00:00:00", "2024-01-14 00:00:29"],
            ["HyperVision/node_sshpwdsm.csv",     "2024-01-15 00:00:56", "2024-01-15 00:01:04"],
            ["HyperVision/node_telnetpwdla.csv",  "2024-01-16 00:00:35", "2024-01-16 00:00:47"],
            ["HyperVision/node_telnetpwdmd.csv",  "2024-01-17 00:00:35", "2024-01-17 00:00:47"],
            ["HyperVision/node_telnetpwdsm.csv",  "2024-01-18 00:00:00", "2024-01-18 00:00:31"],
            ["HyperVision/node_ipidaddr.csv",     "2024-01-19 00:00:00", "2024-01-19 00:00:35"],
            ["HyperVision/node_ipidport.csv",     "2024-01-20 00:00:25", "2024-01-20 00:00:59"],
            ["HyperVision/node_cldaprdos.csv",    "2024-01-21 00:00:03", "2024-01-21 00:00:38"],
            ["HyperVision/node_dnsrdos.csv",      "2024-01-22 00:00:05", "2024-01-22 00:00:40"],
            ["HyperVision/node_memcachedrdos.csv", "2024-01-23 00:00:02", "2024-01-23 00:00:35"],
            ["HyperVision/node_ntprdos.csv",      "2024-01-24 00:00:04", "2024-01-24 00:00:38"],
            ["HyperVision/node_riprdos.csv",      "2024-01-25 00:00:09", "2024-01-25 00:00:42"],
            ["HyperVision/node_ssdprdos.csv",     "2024-01-26 00:00:06", "2024-01-26 00:00:39"],
            ["HyperVision/node_dnsscan.csv",      "2024-01-27 00:00:00", "2024-01-27 00:00:30"],
            ["HyperVision/node_httpscan.csv",     "2024-01-28 00:00:00", "2024-01-28 00:00:32"],
            ["HyperVision/node_httpsscan.csv",    "2024-01-29 00:00:01", "2024-01-29 00:00:34"],
            ["HyperVision/node_icmpscan.csv",     "2024-01-30 00:00:00", "2024-01-30 00:00:34"],
            ["HyperVision/node_ntpscan.csv",      "2024-01-31 00:00:01", "2024-01-31 00:00:30"],
            ["HyperVision/node_sshscan.csv",      "2024-02-01 00:00:00", "2024-02-01 00:02:03"],
            ["HyperVision/node_dns_lrscan.csv",   "2024-02-02 00:00:00", "2024-02-02 00:00:29"],
            ["HyperVision/node_http_lrscan.csv",  "2024-02-03 00:00:00", "2024-02-03 00:00:30"],
            ["HyperVision/node_icmp_lrscan.csv",  "2024-02-04 00:00:03", "2024-02-04 00:00:30"],
            ["HyperVision/node_netbios_lrscan.csv", "2024-02-05 00:00:00", "2024-02-05 00:00:29"],
            ["HyperVision/node_rdp_lrscan.csv",   "2024-02-06 00:00:03", "2024-02-06 00:00:29"],
            ["HyperVision/node_smtp_lrscan.csv",  "2024-02-07 00:00:00", "2024-02-07 00:00:28"],
            ["HyperVision/node_snmp_lrscan.csv",  "2024-02-08 00:00:00", "2024-02-08 00:00:28"],
            ["HyperVision/node_telnet_lrscan.csv", "2024-02-09 00:00:03", "2024-02-09 00:00:27"],
            ["HyperVision/node_vlc_lrscan.csv",   "2024-02-10 00:00:00", "2024-02-10 00:00:28"],
            ["HyperVision/node_rstsdos.csv",      "2024-02-11 00:00:01", "2024-02-11 00:00:34"],
            ["HyperVision/node_synsdos.csv",      "2024-02-12 00:00:09", "2024-02-12 00:00:42"],
            ["HyperVision/node_udpsdos.csv",      "2024-02-13 00:00:00", "2024-02-13 00:00:33"],
        ],
        "test_file_to_attack_idx": [
            ("graph_2_crossfiresm", 0),
            ("graph_3_sshpwdla", 1),
            ("graph_4_ackport", 2),
            ("graph_5_charrdos", 3),
            ("graph_6_sqlscan", 4),
            ("graph_7_ssh_lrscan", 5),
            ("graph_8_icmpsdos", 6),
            ("graph_9_crossfirela", 7),
            ("graph_10_crossfiremd", 8),
            ("graph_11_lrtcpdos02", 9),
            ("graph_12_lrtcpdos05", 10),
            ("graph_13_lrtcpdos10", 11),
            ("graph_14_sshpwdmd", 12),
            ("graph_15_sshpwdsm", 13),
            ("graph_16_telnetpwdla", 14),
            ("graph_17_telnetpwdmd", 15),
            ("graph_18_telnetpwdsm", 16),
            ("graph_19_ipidaddr", 17),
            ("graph_20_ipidport", 18),
            ("graph_21_cldaprdos", 19),
            ("graph_22_dnsrdos", 20),
            ("graph_23_memcachedrdos", 21),
            ("graph_24_ntprdos", 22),
            ("graph_25_riprdos", 23),
            ("graph_26_ssdprdos", 24),
            ("graph_27_dnsscan", 25),
            ("graph_28_httpscan", 26),
            ("graph_29_httpsscan", 27),
            ("graph_30_icmpscan", 28),
            ("graph_31_ntpscan", 29),
            ("graph_32_sshscan", 30),
            ("graph_33_dns_lrscan", 31),
            ("graph_34_http_lrscan", 32),
            ("graph_35_icmp_lrscan", 33),
            ("graph_36_netbios_lrscan", 34),
            ("graph_37_rdp_lrscan", 35),
            ("graph_38_smtp_lrscan", 36),
            ("graph_39_snmp_lrscan", 37),
            ("graph_40_telnet_lrscan", 38),
            ("graph_41_vlc_lrscan", 39),
            ("graph_42_rstsdos", 40),
            ("graph_43_synsdos", 41),
            ("graph_44_udpsdos", 42),
        ],
    },
    "CLEARSCOPE_E5": {
        "raw_dir": "",
        "database": "clearscope_e5",
        "database_all_file": "clearscope_e5",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2019-05",
        "start_end_day_range": (8, 18),
        "train_files": ["graph_8", "graph_9", "graph_10", "graph_11", "graph_12"],
        "val_files": ["graph_13"],
        "test_files": ["graph_14", "graph_15", "graph_17"],
        "unused_files": ["graph_16"],
        "ground_truth_relative_path": [
            "E5-CLEARSCOPE/node_clearscope_e5_appstarter_0515.csv",
            # "E5-CLEARSCOPE/node_clearscope_e5_firefox_0517.csv",
            # "E5-CLEARSCOPE/node_clearscope_e5_lockwatch_0517.csv",
            "E5-CLEARSCOPE/node_clearscope_e5_tester_0517.csv",
        ],
        "attack_to_time_window": [
            [
                "E5-CLEARSCOPE/node_clearscope_e5_appstarter_0515.csv",
                "2019-05-15 15:38:00",
                "2019-05-15 16:19:00",
            ],
            # ["E5-CLEARSCOPE/node_clearscope_e5_firefox_0517.csv", '2019-05-17 11:49:00', '2019-05-17 15:32:00'],
            [
                "E5-CLEARSCOPE/node_clearscope_e5_lockwatch_0517.csv",
                "2019-05-17 15:48:00",
                "2019-05-17 16:01:00",
            ],
            [
                "E5-CLEARSCOPE/node_clearscope_e5_tester_0517.csv",
                "2019-05-17 16:20:00",
                "2019-05-17 16:28:00",
            ],
        ],
    },
    "CLEARSCOPE_E3": {
        "raw_dir": "",
        "database": "clearscope_e3",
        "database_all_file": "clearscope_e3",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2018-04",
        "start_end_day_range": (2, 14),
        "train_files": [
            "graph_3",
            "graph_4",
            "graph_5",
            "graph_7",
            "graph_8",
            "graph_9",
            "graph_10",
        ],
        "val_files": ["graph_2"],
        "test_files": ["graph_11", "graph_12"],
        "unused_files": ["graph_6", "graph_13"],
        "ground_truth_relative_path": [
            "E3-CLEARSCOPE/node_clearscope_e3_firefox_0411.csv",
            # "E3-CLEARSCOPE/node_clearscope_e3_firefox_0412.csv", # due to malicious file downloaded but failed to exec and feture missing, there is no malicious nodes found in database
        ],
        "attack_to_time_window": [
            [
                "E3-CLEARSCOPE/node_clearscope_e3_firefox_0411.csv",
                "2018-04-11 13:54:00",
                "2018-04-11 14:48:00",
            ],
            # ["E3-CLEARSCOPE/node_clearscope_e3_firefox_0412.csv", '2018-04-12 15:18:00', '2018-04-12 15:25:00'],
        ],
    },
    "optc_h201": {
        "raw_dir": "",
        "database": "optc_201",
        "database_all_file": "optc_201",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2019-09",
        "start_end_day_range": (15, 26),
        "train_files": ["graph_19", "graph_20", "graph_21"],
        "val_files": ["graph_22"],
        "test_files": ["graph_23", "graph_24", "graph_25"],
        "unused_files": ["graph_16", "graph_17", "graph_18"],
        "ground_truth_relative_path": [
            "h201/node_h201_0923.csv",
        ],
        "attack_to_time_window": [
            ["h201/node_h201_0923.csv", "2019-09-23 11:23:00", "2019-09-23 13:25:00"],
        ],
    },
    "optc_h501": {
        "raw_dir": "",
        "database": "optc_501",
        "database_all_file": "optc_501",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2019-09",
        "start_end_day_range": (15, 26),
        "train_files": ["graph_19", "graph_20", "graph_21"],
        "val_files": ["graph_22"],
        "test_files": ["graph_23", "graph_24", "graph_25"],
        "unused_files": ["graph_16", "graph_17", "graph_18"],
        "ground_truth_relative_path": [
            "h501/node_h501_0924.csv",
        ],
        "attack_to_time_window": [
            ["h501/node_h501_0924.csv", "2019-09-24 10:28:00", "2019-09-24 15:29:00"],
        ],
    },
    "optc_h051": {
        "raw_dir": "",
        "database": "optc_051",
        "database_all_file": "optc_051",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2019-09",
        "start_end_day_range": (15, 26),
        "train_files": ["graph_19", "graph_20", "graph_21"],
        "val_files": ["graph_22"],
        "test_files": ["graph_23", "graph_24", "graph_25"],
        "unused_files": ["graph_16", "graph_17", "graph_18"],
        "ground_truth_relative_path": [
            "h051/node_h051_0925.csv",
        ],
        "attack_to_time_window": [
            ["h051/node_h051_0925.csv", "2019-09-25 10:29:00", "2019-09-25 14:25:00"],
        ],
    },
    "TRACE_E5": {
        "raw_dir": "",
        "database": "trace_e5",
        "database_all_file": "trace_e5",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2019-05",
        "start_end_day_range": (8, 18),
        "train_files": ["graph_8", "graph_9"],
        "val_files": ["graph_11"],
        "test_files": ["graph_14", "graph_15"],
        "unused_files": ["graph_10", "graph_12", "graph_13", "graph_16", "graph_17"],
        "ground_truth_relative_path": [
            "E5-TRACE/node_Trace_Firefox_Drakon.csv",
        ],
        "attack_to_time_window": [
            [
                "E5-TRACE/node_Trace_Firefox_Drakon.csv",
                "2019-05-14 10:17:00",
                "2019-05-14 11:45:00",
            ],
        ],
    },
    "TRACE_E3": {
        "raw_dir": "",
        "database": "trace_e3",
        "database_all_file": "trace_e3",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2018-04",
        "start_end_day_range": (2, 14),
        "train_files": [
            "graph_3",
            "graph_4",
            "graph_5",
            "graph_7",
            "graph_8",
            "graph_9",
            "graph_6",
            "graph_11",
            "graph_12",
        ],
        "val_files": ["graph_2"],
        "test_files": ["graph_13", "graph_10"],
        "unused_files": [],
        "ground_truth_relative_path": [
            "E3-TRACE/node_trace_e3_firefox_0410.csv",
            "E3-TRACE/node_trace_e3_phishing_executable_0413.csv",
            "E3-TRACE/node_trace_e3_pine_0413.csv",
        ],
        "attack_to_time_window": [
            [
                "E3-TRACE/node_trace_e3_firefox_0410.csv",
                "2018-04-10 09:45:00",
                "2018-04-10 11:10:00",
            ],
            [
                "E3-TRACE/node_trace_e3_phishing_executable_0413.csv",
                "2018-04-13 14:14:00",
                "2018-04-13 14:29:00",
            ],
            ["E3-TRACE/node_trace_e3_pine_0413.csv", "2018-04-13 12:42:00", "2018-04-13 12:54:00"],
        ],
    },
    "FIVEDIRECTIONS_E5": {
        "raw_dir": "",
        "database": "fivedirections_e5",
        "database_all_file": "fivedirections_e5",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2019-05",
        "start_end_day_range": (8, 18),
        "train_files": ["graph_8", "graph_10", "graph_11", "graph_13", "graph_14"],
        "val_files": ["graph_12"],
        "test_files": ["graph_15", "graph_17", "graph_9"],
        "unused_files": ["graph_16"],
        "ground_truth_relative_path": [
            "E5-FIVEDIRECTIONS/node_fivedirections_e5_bits_0515.csv",
            "E5-FIVEDIRECTIONS/node_fivedirections_e5_copykatz_0509.csv",
            "E5-FIVEDIRECTIONS/node_fivedirections_e5_dns_0517.csv",
            "E5-FIVEDIRECTIONS/node_fivedirections_e5_drakon_0517.csv",
        ],
        "attack_to_time_window": [
            [
                "E5-FIVEDIRECTIONS/node_fivedirections_e5_bits_0515.csv",
                "2019-05-15 13:14:00",
                "2019-05-15 13:35:00",
            ],
            [
                "E5-FIVEDIRECTIONS/node_fivedirections_e5_copykatz_0509.csv",
                "2019-05-09 13:25:00",
                "2019-05-09 13:57:00",
            ],
            [
                "E5-FIVEDIRECTIONS/node_fivedirections_e5_dns_0517.csv",
                "2019-05-17 12:46:00",
                "2019-05-17 12:57:00",
            ],
            [
                "E5-FIVEDIRECTIONS/node_fivedirections_e5_drakon_0517.csv",
                "2019-05-17 16:10:00",
                "2019-05-17 16:16:00",
            ],
        ],
    },
    "FIVEDIRECTIONS_E3": {
        "raw_dir": "",
        "database": "fivedirections_e3",
        "database_all_file": "fivedirections_e3",
        "num_node_types": 3,
        "num_edge_types": 10,
        "year_month": "2018-04",
        "start_end_day_range": (2, 14),
        "train_files": [
            "graph_3",
            "graph_5",
            "graph_6",
            "graph_7",
            "graph_8",
            "graph_10",
            "graph_13",
        ],
        "val_files": ["graph_4"],
        "test_files": ["graph_9", "graph_11"],
        "unused_files": ["graph_12"],
        "ground_truth_relative_path": [
            "E3-FIVEDIRECTIONS/node_fivedirections_e3_firefox_0411.csv",
            # "E3-FIVEDIRECTIONS/node_fivedirections_e3_browser_0412.csv",
            "E3-FIVEDIRECTIONS/node_fivedirections_e3_excel_0409.csv",
        ],
        "attack_to_time_window": [
            [
                "E3-FIVEDIRECTIONS/node_fivedirections_e3_firefox_0411.csv",
                "2018-04-11 09:59:00",
                "2018-04-11 10:41:00",
            ],
            # ["E3-FIVEDIRECTIONS/node_fivedirections_e3_browser_0412.csv", '2018-04-12 11:12:00', '2018-04-12 11:15:00'],
            [
                "E3-FIVEDIRECTIONS/node_fivedirections_e3_excel_0409.csv",
                "2018-04-09 15:06:00",
                "2018-04-09 15:43:00",
            ],
        ],
    },
}

# Arguments

TASK_DEPENDENCIES = {
    "construction": [],
    "transformation": ["construction"],
    "featurization": ["transformation"],
    "feat_inference": ["featurization"],
    "batching": ["feat_inference"],
    "training": ["batching"],
    "evaluation": ["training"],
    "triage": ["evaluation"],
}


class AND(list):
    pass


class OR(list):
    pass


class Arg:
    def __init__(self, type, vals: list = None, desc: str = None):
        self.type = type
        self.vals = vals
        self.desc = desc


FEATURIZATIONS_CFG = {
    "word2vec": {
        "alpha": Arg(float),
        "window_size": Arg(int),
        "min_count": Arg(int),
        "use_skip_gram": Arg(bool),
        "num_workers": Arg(int),
        "epochs": Arg(int),
        "compute_loss": Arg(bool),
        "negative": Arg(int),
        "decline_rate": Arg(int),
    },
    "doc2vec": {
        "include_neighbors": Arg(bool),
        "epochs": Arg(int),
        "alpha": Arg(float),
    },
    "fasttext": {
        "min_count": Arg(int),
        "alpha": Arg(float),
        "window_size": Arg(int),
        "negative": Arg(int),
        "num_workers": Arg(int),
        "use_pretrained_fb_model": Arg(bool),
    },
    "alacarte": {
        "walk_length": Arg(int),
        "num_walks": Arg(int),
        "epochs": Arg(int),
        "context_window_size": Arg(int),
        "min_count": Arg(int),
        "use_skip_gram": Arg(bool),
        "num_workers": Arg(int),
        "compute_loss": Arg(bool),
        "add_paths": Arg(bool),
    },
    "temporal_rw": {
        "walk_length": Arg(int),
        "num_walks": Arg(int),
        "trw_workers": Arg(int),
        "time_weight": Arg(str),
        "half_life": Arg(int),
        "window_size": Arg(int),
        "min_count": Arg(int),
        "use_skip_gram": Arg(bool),
        "wv_workers": Arg(int),
        "epochs": Arg(int),
        "compute_loss": Arg(bool),
        "negative": Arg(int),
        "decline_rate": Arg(int),
    },
    "flash": {
        "min_count": Arg(int),
        "workers": Arg(int),
    },
    "hierarchical_hashing": {},
    "magic": {},
    "only_type": {},
    "only_ones": {},
}

ENCODERS_CFG = {
    "tgn": {
        "tgn_memory_dim": Arg(int),
        "tgn_time_dim": Arg(int),
        "use_node_feats_in_gnn": Arg(bool),
        "use_memory": Arg(bool),
        "use_time_order_encoding": Arg(bool),
        "project_src_dst": Arg(bool),
    },
    "graph_attention": {
        "activation": Arg(str),
        "num_heads": Arg(int),
        "concat": Arg(bool),
        "flow": Arg(str),
        "num_layers": Arg(int),
    },
    "sage": {
        "activation": Arg(str),
        "num_layers": Arg(int),
    },
    "gat": {
        "activation": Arg(str),
        "num_heads": Arg(int),
        "concat": Arg(bool),
        "flow": Arg(str),
        "num_layers": Arg(int),
    },
    "gin": {
        "activation": Arg(str),
        "num_layers": Arg(int),
    },
    "sum_aggregation": {},
    "rcaid_gat": {},
    "magic_gat": {
        "num_layers": Arg(int),
        "num_heads": Arg(int),
        "negative_slope": Arg(float),
        "alpha_l": Arg(float),
        "activation": Arg(str),
    },
    "glstm": {},
    "custom_mlp": {
        "architecture_str": Arg(str),
    },
    "none": {},
}

DECODERS_NODE_LEVEL = ["node_mlp", "none", "magic_gat", "nodlink"]
DECODERS_EDGE_LEVEL = ["edge_mlp"]
DECODERS_CFG = {
    "edge_mlp": {
        "architecture_str": Arg(
            str,
            desc="A string describing a simple neural network. Example: if the encoder's output has shape `node_out_dim=128` \
                                setting `architecture_str=linear(2) | relu | linear(0.5)` creates this MLP: nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128), nn.Linear(128, y). \
                                Precisely, in linear(x), x is the multiplier of input neurons. The final layer `nn.Linear(128, y)` is added automatically such that `y` is the \
                                output size matching the downstream objective (e.g. edge type prediction involves predicting 10 edge types, so the output of the decoder should be 10).",
        ),
        "src_dst_projection_coef": Arg(
            int, desc="Multiplier of input neurons to project src and dst nodes."
        ),
    },
    "node_mlp": {
        "architecture_str": Arg(str),
    },
    "magic_gat": {
        "num_layers": Arg(int),
        "num_heads": Arg(int),
        "negative_slope": Arg(float),
        "alpha_l": Arg(float),
        "activation": Arg(str),
    },
    "nodlink": {},
    "inner_product": {},
    "none": {},
}

RECON_LOSSES = ["SCE", "MSE", "MSE_sum", "MAE", "none"]
PRED_LOSSES = ["cross_entropy", "BCE"]
OBJECTIVES_NODE_LEVEL = [
    "predict_node_type",
    "reconstruct_node_features",
    "reconstruct_node_embeddings",
    "reconstruct_masked_features",
]
OBJECTIVES_EDGE_LEVEL = [
    "predict_edge_type",
    "reconstruct_edge_embeddings",
    "predict_edge_contrastive",
]
OBJECTIVES = OBJECTIVES_NODE_LEVEL + OBJECTIVES_EDGE_LEVEL
OBJECTIVES_CFG = {
    # Prediction-based
    "predict_edge_type": {
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
        "balanced_loss": Arg(bool),
        "use_triplet_types": Arg(bool),
    },
    "predict_node_type": {
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
        "balanced_loss": Arg(bool),
    },
    "predict_masked_struct": {
        "loss": Arg(str, vals=OR(PRED_LOSSES)),
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
        "balanced_loss": Arg(bool),
    },
    "detect_edge_few_shot": {
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
    },
    "predict_edge_contrastive": {
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
        "inner_product": {
            "dropout": Arg(float),
        },
    },
    # Reconstruction-based
    "reconstruct_node_features": {
        "loss": Arg(str, vals=OR(RECON_LOSSES)),
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
    },
    "reconstruct_node_embeddings": {
        "loss": Arg(str, vals=OR(RECON_LOSSES)),
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
    },
    "reconstruct_edge_embeddings": {
        "loss": Arg(str, vals=OR(RECON_LOSSES)),
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
    },
    "reconstruct_masked_features": {
        "loss": Arg(str, vals=OR(RECON_LOSSES)),
        "mask_rate": Arg(float),
        "decoder": Arg(
            str, vals=OR(list(DECODERS_CFG.keys())), desc="Decoder used before computing loss."
        ),
        **DECODERS_CFG,
    },
}

SYNTHETIC_ATTACKS = {
    "synthetic_attack_naive": {
        "num_attacks": Arg(int),
        "num_malicious_process": Arg(int),
        "num_unauthorized_file_access": Arg(int),
        "process_selection_method": Arg(str),
    },
}

THRESHOLD_METHODS = ["max_val_loss", "mean_val_loss", "threatrace", "magic", "flash", "nodlink"]

# --- Tasks, subtasks, and argument configurations ---
TASK_ARGS = {
    "construction": {
        "used_method": Arg(
            str, vals=OR(["default", "magic"]), desc="The method to build time window graphs."
        ),
        "use_all_files": Arg(bool),
        "mimicry_edge_num": Arg(int),
        "time_window_size": Arg(
            float,
            desc="The size of each graph in minutes. The notation should always be float (e.g. 10.0). Supports sizes < 1.0.",
        ),
        "use_hashed_label": Arg(bool, desc="Whether to hash the textual features."),
        "fuse_edge": Arg(
            bool, desc="Whether to fuse duplicate sequential edges into a single edge."
        ),
        "node_label_features": {
            "subject": Arg(
                str,
                vals=AND(["type", "path", "cmd_line"]),
                desc="Which features use for process nodes. Features will be concatenated.",
            ),
            "file": Arg(
                str,
                vals=AND(["type", "path"]),
                desc="Which features use for file nodes. Features will be concatenated.",
            ),
            "netflow": Arg(
                str,
                vals=AND(["type", "remote_ip", "remote_port"]),
                desc="Which features use for netflow nodes. Features will be concatenated.",
            ),
        },
        "multi_dataset": Arg(
            str,
            vals=OR(list(DATASET_DEFAULT_CONFIG.keys()) + ["none"]),
            desc="A comma-separated list of datasets on which training is performed. Evaluation is done only the primary dataset run in CLI.",
        ),
    },
    "transformation": {
        "used_methods": Arg(
            str,
            vals=AND(
                ["undirected", "dag", "rcaid_pseudo_graph", "none"] + list(SYNTHETIC_ATTACKS.keys())
            ),
            desc="Applies transformations to graphs after their construction. Multiple transformations can be applied sequentially. Example: `used_methods=undirected,dag`",
        ),
        "rcaid_pseudo_graph": {
            "use_pruning": Arg(bool),
        },
        **SYNTHETIC_ATTACKS,
    },
    "featurization": {
        "emb_dim": Arg(
            int,
            desc="Size of the text embedding. Arg not used by some featurization methods that do not build embeddings.",
        ),
        "epochs": Arg(
            int, desc="Epochs to train the embedding method. Arg not used by some methods."
        ),
        "use_seed": Arg(bool),
        "training_split": Arg(
            str,
            vals=OR(["train", "all"]),
            desc="The partition of data used to train the featurization method.",
        ),
        "multi_dataset_training": Arg(
            bool,
            desc="Whether the featurization method should be trained on all datasets in `multi_dataset`.",
        ),
        "used_method": Arg(
            str,
            vals=OR(list(FEATURIZATIONS_CFG.keys())),
            desc="Algorithms used to create node and edge features.",
        ),
        **FEATURIZATIONS_CFG,
    },
    "feat_inference": {
        "to_remove": Arg(bool),  # TODO: remove
    },
    "batching": {
        "save_on_disk": Arg(
            bool,
            desc="Whether to store the graphs on disk upon building the graphs. \
            Used to avoid re-computation of very complex batching operations that take time. Can take up to 300GB storage for CADETS_E5.",
        ),
        "node_features": Arg(
            str,
            vals=AND(["node_type", "node_emb", "only_ones", "edges_distribution"]),
            desc="Node features to use during GNN training. `node_type` is a one-hot encoded entity type vector, \
                                    `node_emb` refers to the embedding generated during the `featurization` task, `only_ones` is a vector of ones \
                                    with length `node_type`, `edges_distribution` counts emitted and received edges.",
        ),
        "edge_features": Arg(
            str,
            vals=AND(["edge_type", "edge_type_triplet", "msg", "time_encoding", "none"]),
            desc="Edge features to used during GNN training. `edge_type` refers to the system call type, `edge_type_triplet` \
                                considers a same edge type as a new type if source or destination node types are different, `msg` is the message vector \
                                used in the TGN, `time_encoding` encodes temporal order of events with their timestamps in the TGN, `none` uses no features.",
        ),
        "multi_dataset_training": Arg(
            bool, desc="Whether the GNN should be trained on all datasets in `multi_dataset`."
        ),
        "fix_buggy_graph_reindexer": Arg(
            bool,
            desc="A bug has been found in the first version of the framework, where reindexing graphs in shape (N, d) \
                                                slightly modify node features. Setting this to true fixes the bug.",
        ),
        "global_batching": {
            "used_method": Arg(
                str,
                vals=OR(["edges", "minutes", "unique_edge_types", "none"]),
                desc="Flattens the time window-based graphs into a single large \
                            temporal graph and recreate graphs based on the given method. `edges` creates contiguous graphs of size `global_batching_batch_size` edges, \
                            the same applies for `minutes`, `unique_edge_types` builds graphs where each pair of connected nodes share edges with distinct edge types, \
                            `none` uses the default time window-based batching defined in minutes with arg `time_window_size`.",
            ),
            "global_batching_batch_size": Arg(
                int,
                desc="Controls the value associated with `global_batching.used_method` (training+inference).",
            ),
            "global_batching_batch_size_inference": Arg(
                int,
                desc="Controls the value associated with `global_batching.used_method` (inference only).",
            ),
        },
        "intra_graph_batching": {
            "used_methods": Arg(
                str,
                vals=AND(["edges", "tgn_last_neighbor", "none"]),
                desc="Breaks each previously computed graph into even smaller graphs. \
                                `edges` creates contiguous graphs of size `intra_graph_batch_size` edges (if a graph has 2000 edges and `intra_graph_batch_size=1500` \
                                creates two graphs: one with 1500 edges, the other with 500 edges), `tgn_last_neighbor` computes for each graph its associated graph \
                                based on the TGN last neighbor loader, namely a new graph where each node is connected with its last `tgn_neighbor_size` incoming edges.\
                                `none` does not alter any graph.",
            ),
            "edges": {
                "intra_graph_batch_size": Arg(
                    int,
                    desc="Controls the value associated with `global_batching.used_method`.",
                ),
            },
            "tgn_last_neighbor": {
                "tgn_neighbor_size": Arg(
                    int, desc="Number of last neighbors to store for each node."
                ),
                "tgn_neighbor_n_hop": Arg(
                    int,
                    desc="If greater than one, will also gather the last neighbors of neighbors.",
                ),
                "fix_buggy_orthrus_TGN": Arg(
                    bool,
                    desc="A bug has been in the first version of the framework, where the features of last neighbors not appearing \
                                            in the input graph have zero node feature vectors. Setting this arg to true includes the features of all nodes in the TGN graph.",
                ),
                "fix_tgn_neighbor_loader": Arg(
                    bool,
                    desc="We found a minor bug in the original TGN code (https://github.com/pyg-team/pytorch_geometric/issues/10100). This \
                                                is an unofficial fix.",
                ),
                "directed": Arg(
                    bool,
                    desc="The original TGN's loader builds graphs in an undirected way. This makes the graphs purely directed.",
                ),
                "insert_neighbors_before": Arg(
                    bool,
                    desc="Whether to insert the edges of the current graph before loading last neighbors.",
                ),
            },
        },
        "inter_graph_batching": {
            "used_method": Arg(
                str,
                vals=OR(["graph_batching", "none"]),
                desc="Batches multiple graphs into a single large one for parallel training. \
                                Does not support TGN. `graph_batching` batches `inter_graph_batch_size` together, `none` doesn't batch graphs.",
            ),
            "inter_graph_batch_size": Arg(
                int,
                desc="Controls the value associated with `inter_graph_batching.used_method`.",
            ),
        },
    },
    "training": {
        "enable_batch_timing": Arg(bool, desc="Enable timing instrumentation for KDE-eligible batches."),
        "batch_timing_vectors_dir": Arg(str, desc="Path to KDE vectors directory for batch timing (used by baseline configs without kde_params)."),
        "batch_timing_min_occurrences": Arg(int, desc="Min occurrences threshold for taint tracking (default 10)."),
        "use_seed": Arg(bool),
        "deterministic": Arg(
            bool, desc="Whether to force PyTorch to use deterministic algorithms."
        ),
        "num_epochs": Arg(int),
        "patience": Arg(int),
        "lr": Arg(float),
        "weight_decay": Arg(float),
        "node_hid_dim": Arg(int, desc="Number of neurons in the middle layers of the encoder."),
        "node_out_dim": Arg(int, desc="Number of neurons in the last layer of the encoder."),
        "grad_accumulation": Arg(int, desc="Number of epochs to gather gradients before backprop."),
        "inference_device": Arg(str, vals=OR(["cpu", "cuda"]), desc="Device used during testing."),
        "used_method": Arg(str, vals=OR(["default"]), desc="Which training pipeline use."),
        "encoder": {
            "dropout": Arg(float),
            "used_methods": Arg(
                str,
                vals=AND(list(ENCODERS_CFG.keys())),
                desc="First part of the neural network. Usually GNN encoders to capture complex patterns.",
            ),
            "x_is_tuple": Arg(
                bool, desc="Whether to consider nodes differently when being source or destination."
            ),
            **ENCODERS_CFG,
        },
        "decoder": {
            "used_methods": Arg(
                str,
                vals=AND(list(OBJECTIVES_CFG.keys())),
                desc="Second part of the neural network. Usually MLPs specific to the downstream task (e.g. reconstruction of prediction)",
            ),
            **OBJECTIVES_CFG,
            "use_few_shot": Arg(bool, desc="Old feature: need some work to update it."),
            "few_shot": {
                "include_attacks_in_ssl_training": Arg(bool),
                "freeze_encoder": Arg(bool),
                "num_epochs_few_shot": Arg(int),
                "patience_few_shot": Arg(int),
                "lr_few_shot": Arg(float),
                "weight_decay_few_shot": Arg(float),
                "decoder": {
                    "used_methods": Arg(str),
                    **OBJECTIVES_CFG,
                },
            },
        },
    },
    "evaluation": {
        "viz_malicious_nodes": Arg(
            bool,
            desc="Whether to generate images of malicious nodes' neighborhoods (not stable).",
        ),
        "ground_truth_version": Arg(str, vals=OR(["orthrus", "reapr", "none"])),
        "best_model_selection": Arg(
            str,
            vals=OR(["best_adp", "best_discrimination"]),
            desc="Strategy to select the best model across epochs. `best_adp` selects the best model based on the highest ADP score, `best_discrimination` \
                                    selects the model that does the best separation between top-score TPs and top-score FPs.",
        ),
        "used_method": Arg(str),
        "node_evaluation": {
            "threshold_method": Arg(
                str,
                vals=OR(THRESHOLD_METHODS),
                desc="Method to calculate the threshold value used to detect anomalies.",
            ),
            "use_dst_node_loss": Arg(
                bool,
                desc="Whether to consider the loss of destination nodes when computing the node-level scores (maximum loss of a node).",
            ),
            "use_kmeans": Arg(
                bool, desc="Whether to cluster nodes after thresholding as done in Orthrus"
            ),
            "kmeans_top_K": Arg(int, desc="Number of top-score nodes selected before clustering."),
        },
        "tw_evaluation": {
            "threshold_method": Arg(
                str,
                vals=OR(THRESHOLD_METHODS),
                desc="Time-window detection. The code is broken and needs work to be updated.",
            ),
        },
        "node_tw_evaluation": {
            "threshold_method": Arg(
                str,
                vals=OR(THRESHOLD_METHODS),
                desc="Node-level detection where a same node in multiple time windows is \
                    considered as multiple unique nodes. More realistic evaluation for near real-time detection. The code is broken and needs work to be updated.",
            ),
            "use_dst_node_loss": Arg(bool),
            "use_kmeans": Arg(bool),
            "kmeans_top_K": Arg(int),
        },
        "queue_evaluation": {
            "used_method": Arg(
                str,
                vals=OR(["kairos_idf_queue", "provnet_lof_queue"]),
                desc="Queue-level detection as in Kairos. The code is broken and needs work to be updated.",
            ),
            "queue_threshold": Arg(int),
            "kairos_idf_queue": {
                "include_test_set_in_IDF": Arg(bool),
            },
            "provnet_lof_queue": {
                "queue_arg": Arg(str),
            },
        },
        "edge_evaluation": {
            "malicious_edge_selection": Arg(
                str,
                vals=OR(["src_node", "dst_node", "both_nodes"]),
                desc="The ground truth only contains node-level labels. \
                This arg controls the strategy to label edges. `src_nodes` and `dst_nodes` consider an edge as malicious if only its source or only its destination \
                node is malicious. `both` labels an edge as malicious if both end nodes are malicious.",
            ),
            "threshold_method": Arg(str, vals=OR(THRESHOLD_METHODS)),
        },
    },
    "triage": {
        "used_method": Arg(
            str,
            vals=OR(["depimpact"]),
            desc="Post-processing step to reconstruct attack paths or reduce false positives. `depimpact` is used in Orthrus.",
        ),
        "depimpact": {
            "used_method": Arg(
                str, vals=OR(["component", "shortest_path", "1-hop", "2-hop", "3-hop"])
            ),
            "score_method": Arg(str, vals=OR(["degree", "recon_loss", "degree_recon"])),
            "workers": Arg(int),
            "visualize": Arg(bool),
        },
    },
    "postprocessing": {},
    # KDE (Kernel Density Estimation) parameters for time encoding
    "kde_params": {
        "rkhs_dim": Arg(int, desc="Dimension of RKHS vector representation for KDE time encoding."),
        "min_occurrences": Arg(int, desc="Minimum edge occurrences to use KDE (edges with fewer occurrences use fallback encoder)."),
        "bandwidth": Arg(str, desc="KDE bandwidth method (e.g., 'scott', 'silverman')."),
        "n_quadrature_points": Arg(int, desc="Number of Gauss-Hermite quadrature points for RKHS conversion."),
        "time_dim": Arg(int, desc="Output dimension for time encoding."),
        "kde_vectors_dir": Arg(str, desc="Directory containing precomputed {DATASET}_kde_vectors.pt files."),
        "feat_inference_dir": Arg(str, desc="Base artifacts directory containing feat_inference/ (empty = use 'artifacts')."),
        "use_precomputed": Arg(bool, desc="Use offline precomputed RKHS vectors (via kde_computation.py)."),
        "use_timestamp_diffs": Arg(bool, desc="Compute KDE on timestamp differences (inter-arrival times) instead of raw timestamps."),
        "use_summary_stats": Arg(bool, desc="Use simple (first_ts, last_ts, count) summary vectors instead of KDE/DPGMM. Applied to ALL edges (no min_occurrences filter)."),
        "normalize": Arg(str, desc="How loaded vectors enter the model: 'zscore' (per-dimension z-score across edges; default when unset) or 'none' (vectors as built, e.g. the l1-normalised TDF vector of Eq. 20)."),
        "integration": Arg(str, desc="How the projected vector enters the TGN edge features: 'replace' (default when unset; it takes the place of the cos(Linear(dt)) time slot on keyed edges) or 'concat' (every edge keeps the time slot and the projected vector, zeros for unkeyed edges, is appended; edge width grows by tgn_time_dim)."),
        "split_vectors": Arg(bool, desc="Read one feature file per split from kde_vectors_dir/{train,val,test}/ and serve each split's table to the edges processed in that phase (training edges the train table, validation edges the val table, test edges the test table). False: one file serves every lookup."),
        # BayesianGaussianMixtureGPU parameters (used by kde_computation.py offline pipeline)
        "n_components": Arg(int, desc="DP truncation level K (stick-breaking)."),
        "gamma": Arg(float, desc="DP concentration parameter."),
        "max_iter": Arg(int, desc="Max CAVI iterations per batch."),
        "tol": Arg(float, desc="Convergence tolerance."),
        "patience": Arg(int, desc="Early-stop patience (iterations without improvement)."),
        "n_init": Arg(int, desc="Number of independent random restarts."),
        "init_method": Arg(str, desc="Initialisation method: 'kmeans' or 'linear'."),
        "truncate_threshold": Arg(float, desc="Cumulative weight cutoff for pruning inactive components."),
        "max_n_per_edge": Arg(int, desc="Subsample edges with more timestamps than this."),
        "chunk_size": Arg(int, desc="Number of edges processed per GPU batch."),
    },
}

EXPERIMENTS_CONFIG = {
    "training_loop": {
        "run_evaluation": Arg(
            str, vals=OR(["each_epoch", "best_epoch"])
        ),  # (when to run inference on test set)
    },
    "experiment": {
        "used_method": Arg(str, vals=OR(["uncertainty", "none"])),
        "uncertainty": {
            "hyperparameter": {
                "hyperparameters": Arg(str, vals=AND(["lr, num_epochs, text_h_dim, gnn_h_dim"])),
                "iterations": Arg(int),
                "delta": Arg(float),
            },
            "mc_dropout": {
                "iterations": Arg(int),
                "dropout": Arg(float),
            },
            "deep_ensemble": {
                "iterations": Arg(int),
                "restart_from": Arg(str),
            },
            "bagged_ensemble": {
                "iterations": Arg(int),
                "min_num_days": Arg(int),
            },
        },
    },
}
UNCERTAINTY_EXP_YML_FOLDER = "experiments/uncertainty/"
