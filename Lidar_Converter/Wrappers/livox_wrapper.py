#!/usr/bin/env python3
"""
Livox LiDAR wrapper for conversion to standardized formats.

This module provides a unified interface for Livox LiDAR data processing.
Livox sensors (Avia, Horizon, Tele-15, Mid-40/70, HAP) use custom data formats.

The wrapper handles:
- CSV file parsing (exported from Livox Viewer)
- LVX file parsing (Livox custom format)
- Error handling and logging
- Performance monitoring

Note: Livox does not provide a standard Python SDK. This wrapper uses manual
parsing of Livox data formats. For best results, export data to CSV format
using Livox Viewer software.

Supported Livox Models:
- Avia (automotive-grade, 70m-450m range)
- Horizon (compact, 260m range)
- Tele-15 (long-range, 500m)
- Mid-40/70 (industrial, 260m range)
- HAP (high-altitude, 450m range)

Usage:
    wrapper = LivoxWrapper()
    if wrapper.sdk_available:
        result = wrapper.convert_to_las("input.csv", "output.las")
"""

import os
import sys
import subprocess
import time
import struct
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

# Livox SDK imports
LIVOX_SDK_AVAILABLE = False
openpylivox = None

try:
    from openpylivox import openpylivox
    LIVOX_SDK_AVAILABLE = True
except ImportError:
    LIVOX_SDK_AVAILABLE = False
    openpylivox = None

# PCAP parsing dependency
try:
    import dpkt
    DPKT_AVAILABLE = True
except ImportError:
    DPKT_AVAILABLE = False

# CSV parsing dependency
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

# LAS file handling
try:
    import laspy
    LASPY_AVAILABLE = True
except ImportError:
    LASPY_AVAILABLE = False

import numpy as np

from .base_wrapper import BaseVendorWrapper

logger = logging.getLogger(__name__)


class LivoxWrapper(BaseVendorWrapper):
    """
    Livox LiDAR wrapper implementing BaseVendorWrapper interface.
    
    This wrapper provides conversion capabilities for Livox sensors:
    - Avia (automotive-grade)
    - Horizon (compact)
    - Tele-15 (long-range)
    - Mid-40/70 (industrial)
    - HAP (high-altitude)
    
    The wrapper uses pandas for CSV parsing as Livox doesn't provide
    a standard Python SDK. Users should export data to CSV format using
    Livox Viewer software for best compatibility.
    
    Example:
        wrapper = LivoxWrapper()
        if wrapper.sdk_available:
            result = wrapper.convert_to_las(
                input_path="livox_data.csv",
                output_path="output.las"
            )
            if result["success"]:
                print(f"Converted {result['points_converted']} points")
    """
    
    # Supported Livox sensor models
    SUPPORTED_MODELS = [
        "Avia",       # Automotive-grade, 70m-450m range
        "Horizon",    # Compact, 260m range
        "Tele-15",    # Long-range, 500m
        "Mid-40",     # Industrial, 260m range, 40° FOV
        "Mid-70",     # Industrial, 260m range, 70° FOV
        "HAP",        # High-altitude, 450m range
    ]
    
    # Supported input/output formats
    SUPPORTED_INPUT_FORMATS = [".csv", ".lvx", ".lvx2", ".pcap"]
    SUPPORTED_OUTPUT_FORMATS = [".las", ".laz", ".pcd", ".bin", ".csv"]
    
    def __init__(self, sdk_path: Optional[str] = None, raise_on_missing: bool = False):
        """
        Initialize Livox wrapper with SDK validation.
        
        Args:
            sdk_path: Optional path to custom Livox SDK installation
            raise_on_missing: If True, raise exception if pandas not found.
                            If False (default), log warning.
        
        Raises:
            RuntimeError: If raise_on_missing=True and pandas is not available
        """
        super().__init__()
        
        # Check for custom SDK path from environment variable
        if sdk_path is None:
            sdk_path = os.environ.get("LIVOX_SDK_PATH")
        
        self.sdk_path = sdk_path
        self.raise_on_missing = raise_on_missing
        
        # Validate SDK installation
        validation_result = self.validate_sdk_installation()
        
        if not validation_result.get("available", False):
            error_msg = validation_result.get("error", "Livox processing capability not found")
            if raise_on_missing:
                raise RuntimeError(f"Livox processing capability is required but not available: {error_msg}")
            else:
                self.logger.warning(f"Livox processing not fully available: {error_msg}")
                self.sdk_available = False
        else:
            self.sdk_available = True
            self.sdk_version = validation_result.get("version", "pandas-csv-parser")
            self.logger.info(f"Livox processing validated - Method: {validation_result.get('method', 'unknown')}")
    
    def get_vendor_name(self) -> str:
        """Return vendor identifier."""
        return "livox"
    
    def validate_sdk_installation(self) -> Dict[str, Any]:
        """
        Validate Livox processing capability.

        No installable Python SDK exists for Livox file conversion.
        Priority order:
        1. dpkt  — primary method for PCAP/LVX/LVX2 parsing
        2. pandas — fallback for CSV-only input

        Returns:
            dict: Validation result with availability and version info
        """
        result = {
            "available": False,
            "version": None,
            "installation_path": None,
            "method": None,
            "message": "",
            "error": None,
        }

        # Method 1: dpkt — primary method (handles PCAP, LVX, LVX2)
        if DPKT_AVAILABLE:
            try:
                import importlib.metadata
                dpkt_version = importlib.metadata.version("dpkt")
            except Exception:
                dpkt_version = "installed"

            result.update({
                "available": True,
                "version": f"dpkt-{dpkt_version}",
                "method": "dpkt_pcap",
                "message": f"Using dpkt {dpkt_version} for PCAP/LVX parsing",
            })
            return result

        # Method 2: pandas — fallback for CSV input only
        if PANDAS_AVAILABLE:
            try:
                import importlib.metadata
                pandas_version = importlib.metadata.version("pandas")
            except Exception:
                pandas_version = "installed"

            result.update({
                "available": True,
                "version": f"pandas-{pandas_version}",
                "method": "pandas_csv",
                "message": f"Using pandas {pandas_version} for CSV parsing (CSV input only)",
            })
            return result

        # No processing capability found
        result.update({
            "available": False,
            "error": "No Livox processing capability found. Install dpkt: pip install dpkt",
            "message": "Livox processing is not available",
        })
        return result
    
    def convert_to_las(
        self,
        input_path: str,
        output_path: str,
        sensor_model: Optional[str] = None,
        calibration_file: Optional[str] = None,
        preserve_intensity: bool = True,
        max_points: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Convert Livox data file to LAS format.
        
        This method implements the Livox-specific conversion logic while
        maintaining the unified interface defined by BaseVendorWrapper.
        
        Args:
            input_path: Path to input file (.csv, .lvx, .lvx2)
            output_path: Path where .las file will be written
            sensor_model: Optional sensor model (e.g., "Avia", "Horizon")
            calibration_file: Optional calibration file (not typically needed for Livox)
            preserve_intensity: Whether to preserve intensity values
            max_points: Optional limit on number of points to process
            **kwargs: Additional parameters
                
        Returns:
            dict: Conversion result with success status and details
        """
        start_time = time.time()
        
        # Convert max_scans to max_points if provided
        # Livox uses point-based limiting instead of scan-based
        # Approximate: 1 scan ≈ 100,000 points for Livox sensors
        max_scans = kwargs.pop('max_scans', None)
        if max_scans is not None and max_points is None:
            # Estimate points per scan for Livox (typically 50k-100k points per scan)
            estimated_points = max_scans * 100000
            max_points = estimated_points
            self.logger.info(f"Converting max_scans={max_scans} to max_points≈{estimated_points}")
        
        result = {
            "success": False,
            "message": "",
            "output_file": None,
            "conversion_time": 0.0,
            "points_converted": 0,
            "sdk_version_used": self.sdk_version,
            "error": None
        }
        
        # Validate SDK availability
        if not self.sdk_available:
            result["error"] = "Livox processing capability is not available"
            result["message"] = "Cannot convert: pandas library required for Livox CSV parsing"
            self.logger.error(result["error"])
            return result
        
        # Validate input file
        input_validation = self._validate_file_path(input_path, must_exist=True)
        if not input_validation["valid"]:
            result["error"] = input_validation["error"]
            result["message"] = f"Input validation failed: {input_validation['error']}"
            self.logger.error(result["error"])
            return result
        
        # Validate output directory
        output_validation = self._validate_output_directory(output_path)
        if not output_validation["valid"]:
            result["error"] = output_validation["error"]
            result["message"] = f"Output validation failed: {output_validation['error']}"
            self.logger.error(result["error"])
            return result
        
        # Validate file extensions
        input_path_obj = Path(input_path)
        output_path_obj = Path(output_path)
        
        if input_path_obj.suffix.lower() not in self.SUPPORTED_INPUT_FORMATS:
            result["error"] = f"Unsupported input format: {input_path_obj.suffix}"
            result["message"] = f"Livox wrapper supports: {', '.join(self.SUPPORTED_INPUT_FORMATS)}"
            self.logger.error(result["error"])
            return result
        
        if output_path_obj.suffix.lower() != ".las":
            result["error"] = f"Unsupported output format: {output_path_obj.suffix}"
            result["message"] = "Use convert() method for formats other than .las"
            self.logger.error(result["error"])
            return result
        
        try:
            self.logger.info(f"Starting Livox conversion: {input_path} -> {output_path}")
            
            # Perform conversion based on input format
            if input_path_obj.suffix.lower() == ".csv":
                result = self._convert_csv_to_las(
                    input_path,
                    output_path,
                    preserve_intensity,
                    max_points,
                    **kwargs
                )
            elif input_path_obj.suffix.lower() == ".pcap":
                result = self._convert_pcap_to_las(
                    input_path,
                    output_path,
                    preserve_intensity,
                    max_points,
                    **kwargs
                )
            elif input_path_obj.suffix.lower() in [".lvx", ".lvx2"]:
                result = self._convert_lvx_to_las(
                    input_path,
                    output_path,
                    preserve_intensity,
                    max_points,
                    **kwargs
                )
            
            # Calculate conversion time
            conversion_time = time.time() - start_time
            result["conversion_time"] = conversion_time
            result["sdk_version_used"] = self.sdk_version
            
            if result["success"]:
                result["output_file"] = str(output_path)
                self.logger.info(
                    f"Conversion completed: {result['points_converted']} points in {conversion_time:.2f}s"
                )
            else:
                self.logger.error(f"Conversion failed: {result.get('error', 'Unknown error')}")
        
        except Exception as e:
            conversion_time = time.time() - start_time
            result.update({
                "success": False,
                "error": str(e),
                "message": f"Conversion failed: {e}",
                "conversion_time": conversion_time
            })
            self.logger.exception(f"Exception during Livox conversion: {e}")
        
        return result
    
    def _convert_csv_to_las(
        self,
        input_path: str,
        output_path: str,
        preserve_intensity: bool,
        max_points: Optional[int],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Convert Livox CSV file to LAS format.
        
        This method extracts points and creates a LAS file.
        For multi-format support, use _extract_points_from_csv() instead.
        """
        # Extract points array
        points = self._extract_points_from_csv(input_path, preserve_intensity, max_points, **kwargs)
        
        if points is None:
            return {
                "success": False,
                "message": "Failed to extract points from CSV",
                "points_converted": 0,
                "error": "Point extraction failed"
            }
        
        # Create LAS file from points
        try:
            if not LASPY_AVAILABLE:
                return {
                    "success": False,
                    "error": "laspy not available - install with: pip install laspy",
                    "message": "Cannot create LAS file: laspy package required",
                    "points_converted": 0
                }
            
            self.logger.debug(f"Writing LAS file: {output_path}")
            self._create_las_file(points, output_path, preserve_intensity)
            
            return {
                "success": True,
                "message": f"Successfully converted {len(points):,} points from CSV",
                "points_converted": len(points)
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"LAS file creation failed: {e}",
                "points_converted": 0
            }
    
    def _extract_points_from_csv(
        self,
        input_path: str,
        preserve_intensity: bool,
        max_points: Optional[int],
        **kwargs
    ) -> Optional[np.ndarray]:
        """
        Extract point cloud data from Livox CSV file.
        
        Args:
            input_path: Path to CSV file
            preserve_intensity: Whether to include intensity values
            max_points: Optional limit on number of points
            
        Returns:
            numpy array with shape (N, 4) containing [x, y, z, intensity] or None on error
        """
        if not PANDAS_AVAILABLE:
            self.logger.error("pandas not available - install with: pip install pandas")
            return None
        
        try:
            # Read CSV file
            self.logger.debug(f"Reading CSV: {input_path}")
            
            # Read with row limit if specified
            df = pd.read_csv(input_path, nrows=max_points)
            
            self.logger.info(f"CSV columns: {list(df.columns)}")
            self.logger.info(f"Loaded {len(df)} points from CSV")
            
            # Extract point data
            if 'x' not in df.columns or 'y' not in df.columns or 'z' not in df.columns:
                self.logger.error("CSV file missing required columns (x, y, z)")
                return None
            
            # Get coordinates
            x = df['x'].values
            y = df['y'].values
            z = df['z'].values
            
            # Get intensity if available
            if preserve_intensity:
                if 'intensity' in df.columns:
                    intensity = df['intensity'].values
                elif 'reflectivity' in df.columns:
                    intensity = df['reflectivity'].values
                else:
                    intensity = np.ones(len(df)) * 128  # Default intensity
            else:
                intensity = np.zeros(len(df))
            
            # Combine into Nx4 array
            points = np.column_stack([x, y, z, intensity]).astype(np.float32)
            
            self.logger.info(f"Extracted {len(points):,} points from CSV")
            return points
        
        except Exception as e:
            self.logger.exception(f"Error extracting points from CSV: {e}")
            return None
    
    def _convert_pcap_to_las(
        self,
        input_path: str,
        output_path: str,
        preserve_intensity: bool,
        max_points: Optional[int],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Convert Livox PCAP file to LAS format using manual packet parsing.
        
        This method extracts points and creates a LAS file.
        For multi-format support, use _extract_points_from_pcap() instead.
        """
        # Extract points array
        points = self._extract_points_from_pcap(input_path, preserve_intensity, max_points, **kwargs)
        
        if points is None:
            return {
                "success": False,
                "message": "Failed to extract points from PCAP",
                "points_converted": 0,
                "error": "Point extraction failed"
            }
        
        # Create LAS file from points
        try:
            if not LASPY_AVAILABLE:
                return {
                    "success": False,
                    "error": "laspy not available - install with: pip install laspy",
                    "message": "Cannot create LAS file: laspy package required",
                    "points_converted": 0
                }
            
            self.logger.debug(f"Writing LAS file: {output_path}")
            self._create_las_file(points, output_path, preserve_intensity)
            
            return {
                "success": True,
                "message": f"Successfully converted {len(points):,} points from PCAP",
                "points_converted": len(points)
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"LAS file creation failed: {e}",
                "points_converted": 0
            }
    
    def _extract_points_from_pcap(
        self,
        input_path: str,
        preserve_intensity: bool,
        max_points: Optional[int],
        **kwargs
    ) -> Optional[np.ndarray]:
        """
        Extract point cloud data from Livox PCAP file.
        
        Livox packet structure (simplified):
        - UDP payload contains point cloud data
        - Each point: x, y, z (float32), reflectivity (uint8), tag (uint8)
        - Packet size typically 1380 bytes
        
        Args:
            input_path: Path to PCAP file
            preserve_intensity: Whether to include intensity values
            max_points: Optional limit on number of points
            
        Returns:
            numpy array with shape (N, 4) containing [x, y, z, intensity] or None on error
        """
        if not DPKT_AVAILABLE:
            self.logger.error("dpkt not available - install with: pip install dpkt")
            return None
        
        try:
            # Read PCAP file
            self.logger.debug(f"Opening PCAP: {input_path}")
            with open(input_path, 'rb') as f:
                pcap = dpkt.pcap.Reader(f)
                
                # Collect point cloud data
                all_points_list = []
                packet_count = 0
                valid_packet_count = 0
                batch_size = 1000  # Batch vstack operations for memory efficiency
                
                # Limit points if specified
                points_collected = 0
                max_points_limit = max_points if max_points else float('inf')
                
                self.logger.info(f"Processing PCAP packets (max_points: {max_points or 'unlimited'})...")
                self.logger.info(f"Using batched processing (batch_size={batch_size}) for memory efficiency")
                
                for ts, buf in pcap:
                    packet_count += 1
                    
                    if packet_count % 10000 == 0:
                        self.logger.debug(f"Processing packet {packet_count}... ({points_collected} points collected)")
                    
                    try:
                        # Parse Ethernet frame
                        eth = dpkt.ethernet.Ethernet(buf)
                        if eth.type != dpkt.ethernet.ETH_TYPE_IP:
                            continue
                        
                        # Parse IP packet
                        ip = eth.data
                        if ip.p != dpkt.ip.IP_PROTO_UDP:
                            continue
                        
                        # Parse UDP packet
                        udp = ip.data
                        
                        # Check if it's a Livox data port (57000, 56000-56002, 58000)
                        if udp.dport not in [56000, 56001, 56002, 57000, 58000]:
                            continue
                        
                        # Parse Livox packet
                        points = self._parse_livox_packet(
                            udp.data,
                            preserve_intensity
                        )
                        
                        if points is not None and len(points) > 0:
                            all_points_list.append(points)
                            valid_packet_count += 1
                            points_collected += len(points)
                        
                        # OPTIMIZATION: Batch vstack to reduce memory pressure
                        if len(all_points_list) >= batch_size:
                            batch_array = np.vstack(all_points_list)
                            all_points_list = [batch_array]
                        
                        # Check point limit
                        if points_collected >= max_points_limit:
                            self.logger.info(f"Reached max_points limit: {points_collected}")
                            break
                            
                    except (dpkt.dpkt.NeedData, dpkt.dpkt.UnpackError, AttributeError) as e:
                        # Skip malformed packets
                        continue
                    except ValueError:
                        raise
                    except Exception as e:
                        self.logger.warning(f"Error processing packet {packet_count}: {e}")
                        continue
                
                if not all_points_list:
                    self.logger.error("No valid Livox packets found in PCAP file")
                    return None
                
                # Final vstack
                self.logger.debug("Finalizing point cloud...")
                all_points = np.vstack(all_points_list) if len(all_points_list) > 1 else all_points_list[0]
                
                self.logger.info(f"Extracted {len(all_points):,} points from {valid_packet_count} packets")
                return all_points
        
        except ValueError:
            raise
        except Exception as e:
            self.logger.exception(f"Error extracting points from PCAP: {e}")
            return None
    
    def _parse_livox_packet(self, payload: bytes, preserve_intensity: bool) -> Optional[np.ndarray]:
        """
        Parse a single Livox-SDK2 UDP packet (LivoxLidarEthernetPacket).

        Header layout (36 bytes, little-endian):
        - version (uint8, 1 B) @ 0
        - length (uint16, 2 B) @ 1..2
        - time_interval (uint16, 2 B) @ 3..4
        - dot_num (uint16, 2 B) @ 5..6
        - udp_cnt (uint16, 2 B) @ 7..8
        - frame_cnt (uint8, 1 B) @ 9
        - data_type (uint8, 1 B) @ 10
        - time_type (uint8, 1 B) @ 11
        - rsvd (12 B) @ 12..23
        - crc32 (uint32, 4 B) + timestamp (8 B) @ 24..35
        """
        header_size = 36
        if len(payload) < header_size:
            raise ValueError(f"Truncated Livox UDP packet header: {len(payload)} bytes")

        length = struct.unpack('<H', payload[1:3])[0]
        dot_num = struct.unpack('<H', payload[5:7])[0]
        data_type = payload[10]

        if length > len(payload):
            raise ValueError(f"Livox packet length {length} exceeds UDP payload {len(payload)}")

        if data_type == 0x00:
            # kLivoxLidarImuData: skip IMU packets
            return None

        data_bytes = payload[header_size:length]
        if data_type == 0x01:
            pt_size = 14
            expected = dot_num * pt_size
            if len(data_bytes) < expected:
                raise ValueError(f"Truncated Livox CartesianHigh payload: {len(data_bytes)} < {expected}")
            dt = np.dtype([('x', '<i4'), ('y', '<i4'), ('z', '<i4'), ('r', 'u1'), ('tag', 'u1')])
            arr = np.frombuffer(data_bytes[:expected], dtype=dt)
            arr = arr[(arr['x'] != 0) | (arr['y'] != 0) | (arr['z'] != 0)]
            pts = np.empty((len(arr), 4), dtype=np.float32)
            pts[:, 0] = arr['x'] / 1000.0
            pts[:, 1] = arr['y'] / 1000.0
            pts[:, 2] = arr['z'] / 1000.0
            pts[:, 3] = arr['r'] if preserve_intensity else 0.0
            return pts
        elif data_type == 0x02:
            pt_size = 8
            expected = dot_num * pt_size
            if len(data_bytes) < expected:
                raise ValueError(f"Truncated Livox CartesianLow payload: {len(data_bytes)} < {expected}")
            dt = np.dtype([('x', '<i2'), ('y', '<i2'), ('z', '<i2'), ('r', 'u1'), ('tag', 'u1')])
            arr = np.frombuffer(data_bytes[:expected], dtype=dt)
            arr = arr[(arr['x'] != 0) | (arr['y'] != 0) | (arr['z'] != 0)]
            pts = np.empty((len(arr), 4), dtype=np.float32)
            pts[:, 0] = arr['x'] / 100.0
            pts[:, 1] = arr['y'] / 100.0
            pts[:, 2] = arr['z'] / 100.0
            pts[:, 3] = arr['r'] if preserve_intensity else 0.0
            return pts
        elif data_type == 0x03:
            pt_size = 10
            expected = dot_num * pt_size
            if len(data_bytes) < expected:
                raise ValueError(f"Truncated Livox Spherical payload: {len(data_bytes)} < {expected}")
            dt = np.dtype([('depth', '<u4'), ('theta', '<u2'), ('phi', '<u2'), ('r', 'u1'), ('tag', 'u1')])
            arr = np.frombuffer(data_bytes[:expected], dtype=dt)
            arr = arr[arr['depth'] != 0]
            r_m = arr['depth'].astype(np.float64) / 1000.0
            theta = np.radians(arr['theta'].astype(np.float64) / 100.0)
            phi = np.radians(arr['phi'].astype(np.float64) / 100.0)
            sin_t = np.sin(theta)
            pts = np.empty((len(arr), 4), dtype=np.float32)
            pts[:, 0] = (r_m * sin_t * np.cos(phi)).astype(np.float32)
            pts[:, 1] = (r_m * sin_t * np.sin(phi)).astype(np.float32)
            pts[:, 2] = (r_m * np.cos(theta)).astype(np.float32)
            pts[:, 3] = arr['r'] if preserve_intensity else 0.0
            return pts
        else:
            raise ValueError(f"Unsupported Livox PCAP data_type: 0x{data_type:02x}")
    
    def _extract_points(
        self,
        input_path: str,
        preserve_intensity: bool = True,
        max_points: Optional[int] = None,
        **kwargs
    ) -> Optional[np.ndarray]:
        """
        Extract point cloud data from Livox file (any supported format).
        
        Routes to appropriate extraction method based on input file format.
        
        Args:
            input_path: Path to input file (.csv, .pcap, .lvx, .lvx2)
            preserve_intensity: Whether to include intensity values
            max_points: Optional limit on number of points
            **kwargs: Additional parameters
            
        Returns:
            numpy array with shape (N, 4) containing [x, y, z, intensity] or None on error
        """
        input_path_obj = Path(input_path)
        input_format = input_path_obj.suffix.lower()
        
        if input_format == ".csv":
            return self._extract_points_from_csv(input_path, preserve_intensity, max_points, **kwargs)
        elif input_format == ".pcap":
            return self._extract_points_from_pcap(input_path, preserve_intensity, max_points, **kwargs)
        elif input_format in [".lvx", ".lvx2"]:
            return self._extract_points_from_lvx(input_path, preserve_intensity, max_points, **kwargs)
        else:
            self.logger.error(f"Unsupported input format: {input_format}")
            return None
    
    def _convert_lvx_to_las(
        self,
        input_path: str,
        output_path: str,
        preserve_intensity: bool,
        max_points: Optional[int],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Convert Livox LVX/LVX2 file to LAS format.
        
        This method extracts points and creates a LAS file.
        For multi-format support, use _extract_points_from_lvx() instead.
        """
        # Extract points array
        points = self._extract_points_from_lvx(input_path, preserve_intensity, max_points, **kwargs)
        
        if points is None:
            return {
                "success": False,
                "message": "Failed to extract points from LVX",
                "points_converted": 0,
                "error": "Point extraction failed"
            }
        
        # Create LAS file from points
        try:
            if not LASPY_AVAILABLE:
                return {
                    "success": False,
                    "error": "laspy not available - install with: pip install laspy",
                    "message": "Cannot create LAS file: laspy package required",
                    "points_converted": 0
                }
            
            self.logger.debug(f"Writing LAS file: {output_path}")
            self._create_las_file(points, output_path, preserve_intensity)
            
            return {
                "success": True,
                "message": f"Successfully converted {len(points):,} points from LVX",
                "points_converted": len(points)
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"LAS file creation failed: {e}",
                "points_converted": 0
            }
    
    def _extract_points_from_lvx(
        self,
        input_path: str,
        preserve_intensity: bool,
        max_points: Optional[int],
        **kwargs
    ) -> Optional[np.ndarray]:
        """
        Extract point cloud data from Livox LVX/LVX2 file.
        
        LVX file structure:
        - Header (24 bytes): Magic bytes "livox_tech", version, frame duration
        - Device info blocks
        - Frame data blocks with point cloud data
        
        Args:
            input_path: Path to LVX file
            preserve_intensity: Whether to include intensity values
            max_points: Optional limit on number of points
            
        Returns:
            numpy array with shape (N, 4) containing [x, y, z, intensity] or None on error
        """
        try:
            # Read LVX file
            self.logger.debug(f"Opening LVX file: {input_path}")
            
            with open(input_path, 'rb') as f:
                # Read Public Header (24 bytes): signature[16], version[4], magic_code[4]
                header_data = f.read(24)
                if len(header_data) < 24:
                    raise ValueError("Invalid LVX file: header too short")

                magic = header_data[:10]
                if magic != b'livox_tech':
                    raise ValueError(f"Invalid LVX magic bytes: {magic!r}")

                # LVX2 places version[4] at bytes 16..19 (version[0] == 2)
                if header_data[16] == 2:
                    return self._parse_lvx2_stream(
                        f,
                        header_data,
                        preserve_intensity=preserve_intensity,
                        max_points=max_points,
                        max_frames=kwargs.get('max_scans', 1000),
                    )

                # Parse LVX1 header
                version_major = header_data[10]
                version_minor = header_data[11]
                magic_code = struct.unpack('<I', header_data[12:16])[0]
                
                self.logger.info(f"LVX Version: {version_major}.{version_minor}, Magic Code: {magic_code}")
                
                # Read device count
                device_count_data = f.read(1)
                if len(device_count_data) < 1:
                    result["error"] = "Invalid LVX file: cannot read device count"
                    return result
                
                device_count = struct.unpack('<B', device_count_data)[0]
                self.logger.info(f"Number of devices: {device_count}")
                
                # Skip device info blocks (59 bytes per device for LVX1, different for LVX2)
                # For LVX2, the structure is different - skip more conservatively
                if version_major == 1:
                    device_info_size = 59 * device_count
                else:
                    # LVX2 or unknown version - try to find frame data
                    # Skip a reasonable amount and look for frame markers
                    device_info_size = 59 * min(device_count, 10)  # Cap at 10 devices worth
                
                f.read(device_info_size)
                
                # Collect point cloud data
                all_points_list = []
                frame_count = 0
                points_collected = 0
                max_points_limit = max_points if max_points else float('inf')
                max_frames = kwargs.get('max_scans', 1000)  # Use max_scans as max_frames
                batch_size = 100  # Batch vstack operations for memory efficiency
                
                self.logger.info(f"Processing LVX frames (max_frames: {max_frames})...")
                self.logger.info(f"Using batched processing (batch_size={batch_size}) for memory efficiency")
                
                # For LVX2, try a simpler approach: read chunks and parse point data directly
                if version_major != 1:
                    self.logger.info("Detected LVX2 format - using alternative parsing method")
                    # Read rest of file in chunks
                    chunk_size = 1024 * 1024  # 1MB chunks
                    point_size = 14
                    
                    while points_collected < max_points_limit and frame_count < max_frames:
                        chunk = f.read(chunk_size)
                        if not chunk:
                            break
                        
                        # Try to parse points from chunk
                        frame_points = []
                        for offset in range(0, len(chunk) - point_size, point_size):
                            try:
                                x_mm = struct.unpack('<i', chunk[offset:offset+4])[0]
                                y_mm = struct.unpack('<i', chunk[offset+4:offset+8])[0]
                                z_mm = struct.unpack('<i', chunk[offset+8:offset+12])[0]
                                reflectivity = chunk[offset+12]
                                
                                # Convert and filter
                                x, y, z = x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0
                                
                                if abs(x) < 500 and abs(y) < 500 and abs(z) < 500 and abs(x) > 0.01:
                                    frame_points.append([x, y, z, reflectivity if preserve_intensity else 0])
                            except:
                                continue
                        
                        if frame_points:
                            all_points_list.append(np.array(frame_points, dtype=np.float32))
                            points_collected += len(frame_points)
                            frame_count += 1
                            
                            if frame_count % 10 == 0:
                                self.logger.debug(f"Processed {frame_count} chunks, {points_collected} points")
                        
                        # OPTIMIZATION: Batch vstack to reduce memory pressure
                        if len(all_points_list) >= batch_size:
                            batch_array = np.vstack(all_points_list)
                            all_points_list = [batch_array]
                        
                        if frame_count >= max_frames:
                            break
                    
                    # Skip the rest of the LVX1 parsing
                    if all_points_list:
                        # Jump to combining points
                        pass
                    else:
                        result["error"] = "No valid points found in LVX2 file"
                        return result
                else:
                    # Original LVX1 parsing
                    while frame_count < max_frames and points_collected < max_points_limit:
                        # Read frame header (24 bytes)
                        frame_header = f.read(24)
                        if len(frame_header) < 24:
                            break  # End of file
                        
                        # Parse frame header
                        current_offset = struct.unpack('<Q', frame_header[0:8])[0]
                        next_offset = struct.unpack('<Q', frame_header[8:16])[0]
                        frame_index = struct.unpack('<Q', frame_header[16:24])[0]
                        
                        # Calculate frame data size
                        if next_offset > current_offset:
                            frame_size = next_offset - current_offset - 24
                        else:
                            # Last frame or invalid, try to read remaining data
                            current_pos = f.tell()
                            f.seek(0, 2)  # Seek to end
                            file_size = f.tell()
                            f.seek(current_pos)  # Seek back
                            frame_size = file_size - current_pos
                        
                        if frame_size <= 0 or frame_size > 100000000:  # Sanity check (100MB max)
                            break
                        
                        # Read frame data
                        frame_data = f.read(frame_size)
                        if len(frame_data) < frame_size:
                            break
                        
                        # Parse points from frame data
                        # Livox point format: x, y, z (int32, mm), reflectivity (uint8), tag (uint8)
                        # Total: 14 bytes per point
                        point_size = 14
                        num_points = len(frame_data) // point_size
                        
                        frame_points = []
                        for i in range(num_points):
                            offset = i * point_size
                            if offset + point_size > len(frame_data):
                                break
                            
                            try:
                                # Extract point data (coordinates in millimeters)
                                x_mm = struct.unpack('<i', frame_data[offset:offset+4])[0]
                                y_mm = struct.unpack('<i', frame_data[offset+4:offset+8])[0]
                                z_mm = struct.unpack('<i', frame_data[offset+8:offset+12])[0]
                                reflectivity = frame_data[offset+12]
                                tag = frame_data[offset+13]
                                
                                # Convert from millimeters to meters
                                x = x_mm / 1000.0
                                y = y_mm / 1000.0
                                z = z_mm / 1000.0
                                
                                # Drop only true no-return points (local x, y, z all 0)
                                if x_mm == 0 and y_mm == 0 and z_mm == 0:
                                    continue
                                if preserve_intensity:
                                    frame_points.append([x, y, z, reflectivity])
                                else:
                                    frame_points.append([x, y, z, 0])
                            
                            except struct.error:
                                continue
                        
                        if frame_points:
                            all_points_list.append(np.array(frame_points, dtype=np.float32))
                            points_collected += len(frame_points)
                        
                        frame_count += 1
                        
                        # OPTIMIZATION: Batch vstack to reduce memory pressure
                        if len(all_points_list) >= batch_size:
                            batch_array = np.vstack(all_points_list)
                            all_points_list = [batch_array]
                        
                        if frame_count % 100 == 0:
                            self.logger.debug(f"Processed {frame_count} frames, {points_collected} points")
                        
                        if points_collected >= max_points_limit:
                            self.logger.info(f"Reached max_points limit: {points_collected}")
                            break
                
                if not all_points_list:
                    self.logger.error("No valid points found in LVX file")
                    return None
                
                # Final vstack
                self.logger.debug("Finalizing point cloud...")
                all_points = np.vstack(all_points_list) if len(all_points_list) > 1 else all_points_list[0]
                
                self.logger.info(f"Extracted {len(all_points):,} points from {frame_count} frames")
                return all_points
        
        except ValueError:
            raise
        except Exception as e:
            self.logger.exception(f"Error extracting points from LVX: {e}")
            return None

    def _parse_lvx2_stream(
        self,
        f,
        pub_header: bytes,
        preserve_intensity: bool,
        max_points: Optional[int],
        max_frames: int = 1000,
    ) -> Optional[np.ndarray]:
        """
        Parse LVX2 stream per official Livox-SDK2 LVX2 specification.

        Layout:
        - Public Header (24 B): signature[16], version[4], magic_code[4]
        - Private Header (5 B): frame_duration(uint32), device_count(uint8)
        - Device Info (63 B * device_count)
        - Frames: FrameHeader(24 B: curr_offset, next_offset, frame_idx) +
          Packages: BasePackHeader(27 B, data_type@17, length@18..22) + payload
        """
        version = tuple(pub_header[16:20])
        magic_code = struct.unpack('<I', pub_header[20:24])[0]

        pri_header = f.read(5)
        if len(pri_header) < 5:
            raise ValueError("Invalid LVX2 file: private header too short")
        frame_duration, device_count = struct.unpack('<IB', pri_header)

        dev_bytes_len = 63 * device_count
        dev_bytes = f.read(dev_bytes_len)
        if len(dev_bytes) < dev_bytes_len:
            raise ValueError("Invalid LVX2 file: device info block truncated")

        # Parse 63-byte DeviceInfo records and precompute extrinsic transforms
        # Spec: roll/pitch/yaw in degrees (extrinsic X-Y-Z: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)),
        # x/y/z in centimetres (converted to metres via / 100.0 per Livox Viewer 2.6.2).
        device_extrinsics = {}
        for i in range(device_count):
            rec = dev_bytes[i * 63:(i + 1) * 63]
            _, _, lidar_id, _, _, ext_en, roll_d, pitch_d, yaw_d, tx_cm, ty_cm, tz_cm = struct.unpack(
                '<16s16sIBBBffffff', rec
            )
            if ext_en == 1 and any(v != 0.0 for v in (roll_d, pitch_d, yaw_d, tx_cm, ty_cm, tz_cm)):
                r_rad, p_rad, y_rad = np.radians([roll_d, pitch_d, yaw_d])
                cr, sr = np.cos(r_rad), np.sin(r_rad)
                cp, sp = np.cos(p_rad), np.sin(p_rad)
                cy, sy = np.cos(y_rad), np.sin(y_rad)
                rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
                ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
                rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                rot_mat = rz @ ry @ rx
                trans_m = np.array([tx_cm, ty_cm, tz_cm], dtype=np.float64) / 100.0
                device_extrinsics[lidar_id] = (rot_mat, trans_m)

        self.logger.info(
            f"LVX2 v{version[0]}.{version[1]}.{version[2]}.{version[3]} "
            f"(magic=0x{magic_code:08x}, frame_duration={frame_duration}ms, devices={device_count})"
        )

        # Determine file size for final frame bound when next_offset == 0
        pos_frames = f.tell()
        f.seek(0, 2)
        file_size = f.tell()
        f.seek(pos_frames)

        dt_cart_high = np.dtype([
            ('x', '<i4'), ('y', '<i4'), ('z', '<i4'), ('r', 'u1'), ('tag', 'u1')
        ])
        dt_cart_low = np.dtype([
            ('x', '<i2'), ('y', '<i2'), ('z', '<i2'), ('r', 'u1'), ('tag', 'u1')
        ])
        dt_spher = np.dtype([
            ('depth', '<u4'), ('theta', '<u2'), ('phi', '<u2'), ('r', 'u1'), ('tag', 'u1')
        ])

        max_points_limit = max_points if max_points else float('inf')
        all_points_list = []
        frame_count = 0
        points_collected = 0
        batch_size = 100

        while frame_count < max_frames and points_collected < max_points_limit:
            fh = f.read(24)
            if len(fh) == 0:
                break
            if len(fh) < 24:
                raise ValueError("Truncated LVX2 frame header")

            curr_offset, next_offset, _frame_idx = struct.unpack('<QQQ', fh)
            frame_end = next_offset if next_offset > curr_offset else file_size
            if frame_end > file_size:
                raise ValueError(f"LVX2 frame next_offset {frame_end} exceeds file size {file_size}")

            frame_chunks = []
            while f.tell() < frame_end and points_collected < max_points_limit:
                ph = f.read(27)
                if len(ph) < 27:
                    raise ValueError("Truncated LVX2 package header")

                lidar_id = struct.unpack('<I', ph[1:5])[0]
                data_type = ph[17]
                payload_len = struct.unpack('<I', ph[18:22])[0]
                payload = f.read(payload_len)
                if len(payload) < payload_len:
                    raise ValueError("Truncated LVX2 package payload")

                if data_type == 0x00:
                    # kLivoxLidarImuData: skip IMU packets
                    continue
                elif data_type == 0x01:
                    if payload_len % 14 != 0:
                        raise ValueError(f"Invalid CartesianHigh payload length: {payload_len}")
                    arr = np.frombuffer(payload, dtype=dt_cart_high)
                    arr = arr[(arr['x'] != 0) | (arr['y'] != 0) | (arr['z'] != 0)]
                    pts = np.empty((len(arr), 4), dtype=np.float32)
                    pts[:, 0] = arr['x'] / 1000.0
                    pts[:, 1] = arr['y'] / 1000.0
                    pts[:, 2] = arr['z'] / 1000.0
                    pts[:, 3] = arr['r'] if preserve_intensity else 0.0
                elif data_type == 0x02:
                    if payload_len % 8 != 0:
                        raise ValueError(f"Invalid CartesianLow payload length: {payload_len}")
                    arr = np.frombuffer(payload, dtype=dt_cart_low)
                    arr = arr[(arr['x'] != 0) | (arr['y'] != 0) | (arr['z'] != 0)]
                    pts = np.empty((len(arr), 4), dtype=np.float32)
                    pts[:, 0] = arr['x'] / 100.0
                    pts[:, 1] = arr['y'] / 100.0
                    pts[:, 2] = arr['z'] / 100.0
                    pts[:, 3] = arr['r'] if preserve_intensity else 0.0
                elif data_type == 0x03:
                    if payload_len % 10 != 0:
                        raise ValueError(f"Invalid Spherical payload length: {payload_len}")
                    arr = np.frombuffer(payload, dtype=dt_spher)
                    arr = arr[arr['depth'] != 0]
                    r_m = arr['depth'].astype(np.float64) / 1000.0
                    theta = np.radians(arr['theta'].astype(np.float64) / 100.0)
                    phi = np.radians(arr['phi'].astype(np.float64) / 100.0)
                    sin_t = np.sin(theta)
                    pts = np.empty((len(arr), 4), dtype=np.float32)
                    pts[:, 0] = (r_m * sin_t * np.cos(phi)).astype(np.float32)
                    pts[:, 1] = (r_m * sin_t * np.sin(phi)).astype(np.float32)
                    pts[:, 2] = (r_m * np.cos(theta)).astype(np.float32)
                    pts[:, 3] = arr['r'] if preserve_intensity else 0.0
                else:
                    raise ValueError(f"Unsupported LVX2 package data_type: 0x{data_type:02x}")

                if len(pts) > 0:
                    if lidar_id in device_extrinsics:
                        rot_mat, trans_m = device_extrinsics[lidar_id]
                        pts[:, :3] = (pts[:, :3].astype(np.float64) @ rot_mat.T + trans_m).astype(np.float32)
                    frame_chunks.append(pts)
                    points_collected += len(pts)

            if frame_chunks:
                all_points_list.extend(frame_chunks)
                if len(all_points_list) >= batch_size:
                    all_points_list = [np.vstack(all_points_list)]

            frame_count += 1
            if next_offset > curr_offset:
                f.seek(next_offset)
            else:
                break

        if not all_points_list:
            self.logger.error("No point cloud packages found in LVX2 file")
            return None

        all_points = np.vstack(all_points_list) if len(all_points_list) > 1 else all_points_list[0]
        if max_points is not None and len(all_points) > max_points:
            all_points = all_points[:max_points]

        self.logger.info(f"Extracted {len(all_points):,} points from {frame_count} LVX2 frames")
        return all_points
    
    def _create_las_file(self, points: np.ndarray, output_path: str, preserve_intensity: bool) -> None:
        """
        Create LAS file from point cloud data.
        
        Args:
            points: Point cloud array [x, y, z, intensity]
            output_path: Output file path
            preserve_intensity: Whether to include intensity data
        """
        # Create LAS header
        header = laspy.LasHeader(point_format=1, version="1.2")
        header.x_scale = 0.001  # 1mm precision
        header.y_scale = 0.001
        header.z_scale = 0.001
        header.x_offset = float(points[:, 0].mean())
        header.y_offset = float(points[:, 1].mean())
        header.z_offset = float(points[:, 2].mean())
        
        # Create LAS data
        las_file = laspy.LasData(header)
        las_file.x = points[:, 0]
        las_file.y = points[:, 1]
        las_file.z = points[:, 2]
        
        if preserve_intensity and points.shape[1] > 3:
            las_file.intensity = points[:, 3].astype(np.uint16)
        else:
            las_file.intensity = np.zeros(len(points), dtype=np.uint16)
        
        # Write LAS file
        las_file.write(str(output_path))
    
    def convert(
        self,
        input_path: str,
        output_format: str,
        output_path: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generic conversion method supporting multiple output formats.
        
        Routes to format-specific conversion logic based on output_format.
        
        Args:
            input_path: Path to input file
            output_format: Target format ("las", "laz", "pcd", "bin", "csv")
            output_path: Path where output file will be written
            **kwargs: Additional parameters
            
        Returns:
            dict: Conversion result dictionary
        """
        start_time = time.time()
        output_format = output_format.lower().lstrip(".")
        
        # Initialize result dictionary
        result = {
            "success": False,
            "message": "",
            "output_file": None,
            "conversion_time": 0.0,
            "points_converted": 0,
            "sdk_version_used": self.sdk_version,
            "error": None
        }
        
        # Validate SDK availability
        if not self.sdk_available:
            result["error"] = "Livox processing capability is not available"
            result["message"] = "Cannot convert: required libraries not available"
            self.logger.error(result["error"])
            return result
        
        # Validate input file
        input_validation = self._validate_file_path(input_path, must_exist=True)
        if not input_validation["valid"]:
            result["error"] = input_validation["error"]
            result["message"] = f"Input validation failed: {input_validation['error']}"
            self.logger.error(result["error"])
            return result
        
        # Validate output directory
        output_validation = self._validate_output_directory(output_path)
        if not output_validation["valid"]:
            result["error"] = output_validation["error"]
            result["message"] = f"Output validation failed: {output_validation['error']}"
            self.logger.error(result["error"])
            return result
        
        try:
            # Convert max_scans to max_points if provided
            # Livox uses point-based limiting instead of scan-based
            # Approximate: 1 scan ≈ 100,000 points for Livox sensors
            max_points = kwargs.pop('max_points', None)
            max_scans = kwargs.pop('max_scans', None)
            
            if max_scans is not None and max_points is None:
                # Estimate points per scan for Livox (typically 50k-100k points per scan)
                estimated_points = max_scans * 100000
                max_points = estimated_points
                self.logger.info(f"Converting max_scans={max_scans} to max_points≈{estimated_points}")
            
            self.logger.info(f"Starting Livox conversion: {input_path} -> {output_path} ({output_format})")
            
            # Route to appropriate format handler
            if output_format == "las":
                # Use existing convert_to_las method
                result = self.convert_to_las(input_path, output_path, max_points=max_points, **kwargs)
                
            elif output_format == "laz":
                # Extract points, create LAS, then compress to LAZ
                preserve_intensity = kwargs.pop("preserve_intensity", True)
                
                points = self._extract_points(input_path, preserve_intensity, max_points, **kwargs)
                
                if points is None or len(points) == 0:
                    result["error"] = "Failed to extract points from input file"
                    result["message"] = "Point extraction failed"
                    self.logger.error(result["error"])
                    return result
                
                # Create temporary LAS file
                las_path = str(Path(output_path).with_suffix(".las"))
                
                try:
                    if not LASPY_AVAILABLE:
                        result["error"] = "laspy not available - install with: pip install laspy"
                        result["message"] = "Cannot create LAS file: laspy package required"
                        return result
                    
                    self._create_las_file(points, las_path, preserve_intensity)
                    
                    # Compress to LAZ
                    compression_result = self._compress_las_to_laz(las_path, output_path)
                    
                    if compression_result["success"]:
                        result["success"] = True
                        result["points_converted"] = len(points)
                        result["output_file"] = compression_result["output_file"]
                        result["message"] = f"Successfully converted {len(points):,} points to LAZ"
                        
                        if "warning" in compression_result:
                            result["warning"] = compression_result["warning"]
                        
                        # Clean up temporary LAS file if LAZ was created
                        if compression_result["output_file"] != las_path and Path(las_path).exists():
                            Path(las_path).unlink()
                    else:
                        result["error"] = compression_result.get("error", "LAZ compression failed")
                        result["message"] = "Failed to compress LAS to LAZ"
                        
                except Exception as e:
                    result["error"] = str(e)
                    result["message"] = f"LAZ conversion failed: {e}"
                    self.logger.exception(f"Error in LAZ conversion: {e}")
                
            elif output_format == "pcd":
                # Extract points and convert to PCD
                preserve_intensity = kwargs.pop("preserve_intensity", True)
                
                points = self._extract_points(input_path, preserve_intensity, max_points, **kwargs)
                
                if points is None or len(points) == 0:
                    result["error"] = "Failed to extract points from input file"
                    result["message"] = "Point extraction failed"
                    self.logger.error(result["error"])
                    return result
                
                # Convert to PCD using BaseVendorWrapper helper
                pcd_result = self._points_to_pcd(points, output_path, preserve_intensity)
                
                if pcd_result["success"]:
                    result["success"] = True
                    result["points_converted"] = pcd_result["points_converted"]
                    result["output_file"] = pcd_result["output_file"]
                    result["message"] = f"Successfully converted {pcd_result['points_converted']:,} points to PCD"
                else:
                    result["error"] = pcd_result.get("error", "PCD conversion failed")
                    result["message"] = pcd_result.get("error", "Failed to convert to PCD")
                
            elif output_format == "bin":
                # Extract points and convert to BIN
                preserve_intensity = kwargs.pop("preserve_intensity", True)
                
                points = self._extract_points(input_path, preserve_intensity, max_points, **kwargs)
                
                if points is None or len(points) == 0:
                    result["error"] = "Failed to extract points from input file"
                    result["message"] = "Point extraction failed"
                    self.logger.error(result["error"])
                    return result
                
                # Convert to BIN using BaseVendorWrapper helper
                bin_result = self._points_to_bin(points, output_path)
                
                if bin_result["success"]:
                    result["success"] = True
                    result["points_converted"] = bin_result["points_converted"]
                    result["output_file"] = bin_result["output_file"]
                    result["message"] = f"Successfully converted {bin_result['points_converted']:,} points to BIN"
                else:
                    result["error"] = bin_result.get("error", "BIN conversion failed")
                    result["message"] = bin_result.get("error", "Failed to convert to BIN")
                
            elif output_format == "csv":
                # Extract points and convert to CSV
                preserve_intensity = kwargs.pop("preserve_intensity", True)
                
                points = self._extract_points(input_path, preserve_intensity, max_points, **kwargs)
                
                if points is None or len(points) == 0:
                    result["error"] = "Failed to extract points from input file"
                    result["message"] = "Point extraction failed"
                    self.logger.error(result["error"])
                    return result
                
                # Convert to CSV using BaseVendorWrapper helper
                csv_result = self._points_to_csv(points, output_path, preserve_intensity)
                
                if csv_result["success"]:
                    result["success"] = True
                    result["points_converted"] = csv_result["points_converted"]
                    result["output_file"] = csv_result["output_file"]
                    result["message"] = f"Successfully converted {csv_result['points_converted']:,} points to CSV"
                else:
                    result["error"] = csv_result.get("error", "CSV conversion failed")
                    result["message"] = csv_result.get("error", "Failed to convert to CSV")
                
            else:
                result["error"] = f"Unsupported output format: {output_format}"
                result["message"] = f"Supported formats: {', '.join(self.SUPPORTED_OUTPUT_FORMATS)}"
                self.logger.error(result["error"])
            
            # Calculate conversion time
            conversion_time = time.time() - start_time
            result["conversion_time"] = conversion_time
            
            if result["success"]:
                self.logger.info(
                    f"Conversion completed: {result['points_converted']} points in {conversion_time:.2f}s"
                )
            else:
                self.logger.error(f"Conversion failed: {result.get('error', 'Unknown error')}")
        
        except Exception as e:
            conversion_time = time.time() - start_time
            result.update({
                "success": False,
                "error": str(e),
                "message": f"Conversion failed: {e}",
                "conversion_time": conversion_time
            })
            self.logger.exception(f"Exception during Livox conversion: {e}")
        
        return result
    
    def get_vendor_info(self) -> Dict[str, Any]:
        """
        Get Livox vendor capabilities and information.
        
        Returns:
            dict: Vendor information dictionary
        """
        return {
            "vendor": "livox",
            "supported_input_formats": self.SUPPORTED_INPUT_FORMATS,
            "supported_output_formats": self.SUPPORTED_OUTPUT_FORMATS,
            "sdk_version": self.sdk_version,
            "supported_sensor_models": self.SUPPORTED_MODELS,
            "requires_calibration": False,  # Livox doesn't typically need external calibration
            "status": "available" if self.sdk_available else "not_installed",
            "sdk_available": self.sdk_available,
            "installation_method": "pandas_csv" if PANDAS_AVAILABLE else "unavailable",
            "notes": "For best results, export Livox data to CSV format using Livox Viewer"
        }
    
    def validate_conversion(
        self,
        input_path: str,
        output_path: str
    ) -> bool:
        """
        Validate that a conversion output is valid.
        
        Checks:
        - File exists and is readable
        - File format is valid (LAS/LAZ/PCD/BIN/CSV)
        - Point count is reasonable (> 0)
        
        Args:
            input_path: Original input file (for reference)
            output_path: Path to generated output file
            
        Returns:
            bool: True if output is valid, False otherwise
        """
        output_path_obj = Path(output_path)
        
        # Check file exists
        if not output_path_obj.exists():
            self.logger.error(f"Output file not found: {output_path}")
            return False
        
        # Check file is readable
        if not output_path_obj.is_file():
            self.logger.error(f"Output path is not a file: {output_path}")
            return False
        
        # Check file size is reasonable (> 0 bytes)
        if output_path_obj.stat().st_size == 0:
            self.logger.error(f"Output file is empty: {output_path}")
            return False
        
        # Determine format from extension
        file_ext = output_path_obj.suffix.lower()
        
        # Validate based on format
        try:
            if file_ext in ['.las', '.laz']:
                # Validate LAS/LAZ file structure
                if not LASPY_AVAILABLE:
                    self.logger.warning("laspy not available - skipping LAS validation")
                    return True  # Assume valid if we can't validate
                
                las_file = laspy.read(output_path)
                point_count = len(las_file.points)
                
                if point_count == 0:
                    self.logger.error("Output file contains no points")
                    return False
                
                self.logger.info(f"Validation passed: {point_count:,} points in output file")
                return True
                
            elif file_ext == '.pcd':
                # Basic PCD validation - check header
                with open(output_path, 'r') as f:
                    first_line = f.readline().strip()
                    if not first_line.startswith('# .PCD'):
                        self.logger.error("Invalid PCD file header")
                        return False
                self.logger.info(f"Validation passed: PCD file structure valid")
                return True
                
            elif file_ext == '.bin':
                # BIN validation - check file size is multiple of 16 bytes (4 floats)
                file_size = output_path_obj.stat().st_size
                if file_size % 16 != 0:
                    self.logger.error(f"Invalid BIN file size: {file_size} (not multiple of 16)")
                    return False
                point_count = file_size // 16
                self.logger.info(f"Validation passed: {point_count:,} points in BIN file")
                return True
                
            elif file_ext == '.csv':
                # CSV validation - check header
                with open(output_path, 'r') as f:
                    first_line = f.readline().strip()
                    if not first_line.startswith('x,y,z'):
                        self.logger.error("Invalid CSV file header")
                        return False
                self.logger.info(f"Validation passed: CSV file structure valid")
                return True
                
            else:
                self.logger.warning(f"Unknown format {file_ext} - skipping validation")
                return True
        
        except Exception as e:
            self.logger.error(f"Validation failed: {e}")
            return False