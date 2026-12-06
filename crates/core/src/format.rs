//! 文本格式化：算术表达式规整与求值（对齐 `format.ts` 的 `toMath`）。

use anyhow::{anyhow, Result};

use crate::captcha::ocr::normalize_nfkc;

fn map_char(ch: char) -> Option<char> {
    let mapped = match ch {
        '零' | '〇' => '0',
        '一' | '壹' | '①' => '1',
        '二' | '贰' | '②' => '2',
        '三' | '叁' | '③' => '3',
        '四' | '肆' | '④' => '4',
        '五' | '伍' | '⑤' => '5',
        '六' | '陆' | '⑥' => '6',
        '七' | '柒' | '⑦' => '7',
        '八' | '捌' | '⑧' => '8',
        '九' | '玖' | '⑨' => '9',
        '加' | '﹢' | '⁺' | '₊' => '+',
        '减' | '–' | '—' | '−' | '﹣' | '⁻' | '₋' | '_' | 'ˍ' | '‾' => '-',
        '乘' | '✕' | '✖' | '×' | 'Ⅹ' | 'ⅹ' | 'x' | 'X' => '*',
        '除' | '÷' | '⁄' | '∕' => '/',
        '等' | '＝' | '﹦' | '≈' => '=',
        _ => return None,
    };
    Some(mapped)
}

/// 复刻 `toMath`：NFKC 规范化 → 字符映射 → 截断等号 → 过滤非法字符。
pub fn to_math(input: &str) -> String {
    let normalized = normalize_nfkc(input.trim());

    let mapped: String = normalized
        .chars()
        .map(|c| map_char(c).unwrap_or(c))
        .collect();

    // 去掉结尾的 '='
    let trimmed = mapped.trim_end_matches('=');
    // 截断第一个 '=' 之后的内容
    let head = trimmed.split('=').next().unwrap_or("");

    head.chars()
        .filter(|c| c.is_ascii_digit() || "+-*/.=".contains(*c))
        .collect()
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    _src: &'a str,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            chars: src.chars().collect(),
            pos: 0,
            _src: src,
        }
    }

    fn skip_space(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<char> {
        self.skip_space();
        self.chars.get(self.pos).copied()
    }

    fn parse(&mut self) -> Result<f64> {
        let v = self.expr()?;
        self.skip_space();
        if self.pos != self.chars.len() {
            return Err(anyhow!("unexpected token"));
        }
        Ok(v)
    }

    fn expr(&mut self) -> Result<f64> {
        let mut v = self.term()?;
        loop {
            match self.peek() {
                Some('+') => {
                    self.pos += 1;
                    v += self.term()?;
                }
                Some('-') => {
                    self.pos += 1;
                    v -= self.term()?;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn term(&mut self) -> Result<f64> {
        let mut v = self.factor()?;
        loop {
            match self.peek() {
                Some('*') => {
                    self.pos += 1;
                    v *= self.factor()?;
                }
                Some('/') => {
                    self.pos += 1;
                    v /= self.factor()?;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn factor(&mut self) -> Result<f64> {
        match self.peek() {
            Some('-') => {
                self.pos += 1;
                Ok(-self.factor()?)
            }
            Some('(') => {
                self.pos += 1;
                let v = self.expr()?;
                if self.peek() != Some(')') {
                    return Err(anyhow!("unbalanced parenthesis"));
                }
                self.pos += 1;
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => {
                let start = self.pos;
                while self.pos < self.chars.len()
                    && (self.chars[self.pos].is_ascii_digit() || self.chars[self.pos] == '.')
                {
                    self.pos += 1;
                }
                let text: String = self.chars[start..self.pos].iter().collect();
                text.parse::<f64>()
                    .map_err(|_| anyhow!("invalid number: {text}"))
            }
            _ => Err(anyhow!("unexpected token")),
        }
    }
}

/// 计算四则运算表达式（等价于 `Function('return (...)'）` 的数值结果）。
pub fn eval_expression(expr: &str) -> Result<f64> {
    if expr.trim().is_empty() {
        return Err(anyhow!("empty expression"));
    }
    Parser::new(expr).parse()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_parsing() {
        assert_eq!(eval_expression("13+36").unwrap(), 49.0);
        assert_eq!(eval_expression("30*6").unwrap(), 180.0);
        assert_eq!(eval_expression("57-12").unwrap(), 45.0);
        assert_eq!(eval_expression("8/2").unwrap(), 4.0);
        assert!(eval_expression("1+").is_err());
    }

    #[test]
    fn math_normalization() {
        assert_eq!(to_math("８乘三＝"), "8*3");
        assert_eq!(to_math("54减20"), "54-20");
        assert_eq!(to_math("12+3=?"), "12+3");
    }
}
