#ifndef GUTR_PARSER_HPP
#define GUTR_PARSER_HPP

#include <string>
#include "gutr_vm.hpp"

namespace uzaleat {

class GUTRParser {
public:
    bool parse(const std::string& source, GUTRProgram& program);
};

} // namespace uzaleat

#endif
