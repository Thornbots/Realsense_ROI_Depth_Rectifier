// Copyright 2026 Thornbots
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef ARMOR_GEOMETRY_YAML_HPP_
#define ARMOR_GEOMETRY_YAML_HPP_

#include <fstream>
#include <regex>
#include <stdexcept>
#include <string>

// A number from config/armor_geometry.yaml, the file robots load.
inline double armorGeometryValue(const std::string & key)
{
  std::ifstream file(ARMOR_GEOMETRY_YAML);
  const std::regex line_re(
    "^\\s*" + std::regex_replace(key, std::regex("\\."), "\\.") + ":\\s*([-+0-9.eE]+)");
  std::string line;
  std::smatch m;
  while (std::getline(file, line)) {
    if (std::regex_search(line, m, line_re)) {return std::stod(m[1]);}
  }
  throw std::runtime_error(key + " is missing from " ARMOR_GEOMETRY_YAML);
}

#endif  // ARMOR_GEOMETRY_YAML_HPP_
