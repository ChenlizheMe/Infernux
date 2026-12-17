#pragma once

#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>
#include <type_traits>

namespace infernux
{
// Parse the right hand side once, then apply a compound assignment to each
// selected value independently. A bare sign always belongs to the number.
struct NumericExpression
{
    char operation = '=';
    double operand = 0;

    template <typename T> bool Apply(T &value) const
    {
        double result = operand;
        switch (operation) {
        case '+':
            result = value + operand;
            break;
        case '-':
            result = value - operand;
            break;
        case '*':
            result = value * operand;
            break;
        case '/':
            result = value / operand;
            break;
        }
        if (!std::isfinite(result))
            return false;
        if constexpr (std::is_integral_v<T>) {
            // Do not silently truncate a fraction or round a wide integer.
            constexpr double exact = 9007199254740991.0;
            if (std::trunc(result) != result || std::abs(result) > exact ||
                (operation != '=' && std::abs(static_cast<double>(value)) > exact))
                return false;
        }
        if (result < std::numeric_limits<T>::lowest() || result > std::numeric_limits<T>::max())
            return false;
        value = static_cast<T>(result);
        return true;
    }

    static std::optional<NumericExpression> Parse(std::string_view input);
};

namespace detail
{
class NumericParser
{
  public:
    explicit NumericParser(std::string_view input) : m_text(input)
    {
    }

    std::optional<NumericExpression> Parse()
    {
        NumericExpression expression;
        SkipSpaces();
        if (m_text.size() >= 2 && m_text[1] == '=' && IsOperator(m_text[0])) {
            expression.operation = m_text[0];
            m_text.remove_prefix(2);
        }
        if (!Read(expression.operand, 0, 0) || !m_text.empty() ||
            (expression.operation == '/' && expression.operand == 0))
            return std::nullopt;
        return expression;
    }

  private:
    std::string_view m_text;

    static bool IsOperator(char c)
    {
        return c == '+' || c == '-' || c == '*' || c == '/';
    }

    void SkipSpaces()
    {
        while (!m_text.empty() && (m_text.front() == ' ' || m_text.front() == '\t'))
            m_text.remove_prefix(1);
    }

    bool Read(double &value, int minPrecedence, int depth)
    {
        SkipSpaces();
        if (depth > 32 || m_text.empty())
            return false;
        const char first = m_text.front();
        if (first == '(' || first == '+' || first == '-') {
            m_text.remove_prefix(1);
            if (!Read(value, first == '(' ? 0 : 3, depth + 1))
                return false;
            if (first == '(') {
                if (m_text.empty() || m_text.front() != ')')
                    return false;
                m_text.remove_prefix(1);
            } else if (first == '-') {
                value = -value;
            }
        } else {
            const auto parsed = std::from_chars(m_text.data(), m_text.data() + m_text.size(), value);
            if (parsed.ec != std::errc{} || !std::isfinite(value))
                return false;
            m_text.remove_prefix(parsed.ptr - m_text.data());
        }
        for (;;) {
            SkipSpaces();
            if (m_text.empty() || !IsOperator(m_text.front()))
                return true;
            const char op = m_text.front();
            const int precedence = op == '+' || op == '-' ? 1 : 2;
            if (precedence < minPrecedence)
                return true;
            m_text.remove_prefix(1);
            double rhs;
            if (!Read(rhs, precedence + 1, depth + 1) || (op == '/' && rhs == 0))
                return false;
            switch (op) {
            case '+':
                value += rhs;
                break;
            case '-':
                value -= rhs;
                break;
            case '*':
                value *= rhs;
                break;
            case '/':
                value /= rhs;
                break;
            }
            if (!std::isfinite(value))
                return false;
        }
    }
};
} // namespace detail

inline std::optional<NumericExpression> NumericExpression::Parse(std::string_view input)
{
    return detail::NumericParser(input).Parse();
}
} // namespace infernux
